#!/usr/bin/env python3
"""Versioned performance readout for the instinct inference engine.

Measurement is benchmark-owned: this file spawns the engine CLI (and the
existing parity scripts) and writes self-describing JSON. It never links or
imports inference code (I9). The committed baseline and the regression gate
live here too so there is one threshold implementation.

See docs/design/19-perf-readout.md and benchmark/README.md.

Subcommands:
  run     measure a suite tier and optionally gate it against a baseline
  accept  accept two independent clean runs as a committed baseline tier
  gate    compare an existing run (and optional confirmation run) to a baseline
  report  print a commit-ordered trend from recorded runs
  parity  run the existing logits/generation parity workflows for a suite
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import dataclasses
import hashlib
import http.client
import itertools
import json
import math
import os
import platform
import secrets
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "contract" / "python"))
from instinct_contract.validator import validate_document as _validate  # noqa: E402

DEFAULT_SUITE = ROOT / "benchmark" / "suite" / "suite.v1.json"
DEFAULT_RESULTS = ROOT / "benchmark" / "results" / "readout"
DEFAULT_LLAMA_REFERENCE = ROOT / "benchmark" / "baseline" / "llama-bench-reference.json"
DEFAULT_SERVING_REFERENCE = ROOT / "benchmark" / "baseline" / "serving-readout.json"
LLAMA_REFERENCE_SCHEMA_PATH = (ROOT / "contract" / "schema" /
                               "instinct-llama-reference.v1.json")
SERVING_REFERENCE_SCHEMA_PATH = (ROOT / "contract" / "schema" /
                                 "instinct-serving-readout.v1.json")
README_BEGIN = "<!-- perf-readout:begin -->"
README_END = "<!-- perf-readout:end -->"
SERVING_BEGIN = "<!-- perf-serving:begin -->"
SERVING_END = "<!-- perf-serving:end -->"
# The README table's rows, in prompt order, mapped from suite case ids.
README_CASES = (("ctx-128", "128"), ("ctx-1024", "1K"),
                ("ctx-4096", "4K"), ("ctx-32768", "32K"))
DEFAULT_CLI = "build-cuda-release/inference/instinct-cli"
DEFAULT_SERVER = ROOT / "build-cuda-release" / "inference" / "instinct-server"
MODEL_HASH_CACHE = ROOT / "benchmark" / "results" / ".cache" / "model-sha256.json"
MANIFEST_SCHEMA_PATH = ROOT / "contract" / "schema" / "run-manifest.v1.json"
BENCH_SCHEMA_PATH = ROOT / "contract" / "schema" / "instinct-benchmark.v1.json"
PARITY_SCHEMA_PATH = ROOT / "contract" / "schema" / "readout-parity.v1.json"
RUN_SCHEMA_PATH = ROOT / "contract" / "schema" / "readout-run.v1.json"
GATE_SCHEMA_PATH = ROOT / "contract" / "schema" / "readout-gate.v1.json"
BASELINE_SCHEMA_PATH = ROOT / "contract" / "schema" / "readout-baseline.v1.json"
BUILD_SCHEMA_PATH = ROOT / "contract" / "schema" / "instinct-build.v1.json"
HANDOFF_SCHEMA_PATH = ROOT / "contract" / "schema" / "instinct-handoff.v1.json"
# The server entry embeds this harness's whole readout, so its schema lives in
# contract/ like every other cross-boundary document rather than in the harness.
# That contract has its own version axis and accepts any
# `instinct-server-parity.vN` readout, so a harness round bumps only the
# artifact's own schema string.
SERVER_PARITY_SCHEMA_PATH = (ROOT / "contract" / "schema" /
                             "instinct-server-parity.v1.json")
# The exploratory server-vs-llama comparison is stored as a readout too, so its
# shape is a contract even though no threshold is gated yet.
SERVER_COMPARE_SCHEMA_PATH = (ROOT / "contract" / "schema" /
                              "instinct-server-compare.v1.json")

SUITE_SCHEMA = "readout-suite.v1"
BENCH_SCHEMA = "instinct-benchmark.v1"
RUN_SCHEMA = "readout-run.v1"
BASELINE_SCHEMA = "readout-baseline.v1"
PARITY_SCHEMA = "readout-parity.v1"
HANDOFF_SCHEMA = "instinct-handoff.v1"
# Cheapest deterministic check first; expensive reference checks stop at the
# first failure.
PARITY_KINDS = ("server", "logits", "generation")
# Contract for each reference kind's embedded compare report (server entries
# embed the whole server_parity readout under `artifact` instead).
COMPARE_SCHEMA_BY_KIND = {
    "logits": ROOT / "contract" / "schema" / "instinct-compare.v1.json",
    "generation": ROOT / "contract" / "schema" / "instinct-token-compare.v1.json",
}
GATE_SCHEMA = "readout-gate.v1"
MANIFEST_SCHEMA = "run-manifest.v1"
BENCH_PRODUCER = "bench.py"
BENCH_VERSION = "1"

EXIT_OK = 0
EXIT_REGRESSION = 1
EXIT_USAGE = 2
EXIT_SKIP = 3
EXIT_STALE = 4
EXIT_NOISY = 5
EXIT_PARTIAL = 6

Z_SCORE = 4.0
PROMOTE_MIN_SCORE = 1.02
MAX_GPU_TEMPERATURE_C = 80.0
MIB = 1024 * 1024

# Metric policy lives in one table; gate, accept and report all read it.
METRICS = {
    "prefill_tokens_per_s": {
        "higher_is_better": True, "rel_floor": 0.01, "abs_floor": 0.0,
        "gate": True, "required_for_promotion": True, "scored": True,
    },
    "decode_tokens_per_s": {
        "higher_is_better": True, "rel_floor": 0.01, "abs_floor": 0.0,
        "gate": True, "required_for_promotion": True, "scored": True,
    },
    "peak_device_bytes": {
        "higher_is_better": False, "rel_floor": 0.10,
        "abs_floor": 512 * MIB, "gate": True,
        "required_for_promotion": True, "scored": False,
    },
    "max_rss_kb": {
        "higher_is_better": False, "rel_floor": 0.10, "abs_floor": 0.0,
        "gate": False, "required_for_promotion": False, "scored": False,
    },
    "wall_s": {
        "higher_is_better": False, "rel_floor": 0.10, "abs_floor": 0.0,
        "gate": False, "required_for_promotion": False, "scored": False,
    },
}

# The CSV projection is the gate metrics, in the table's order, so a gate
# metric added to METRICS above is exported without a second list.
GATE_METRICS = tuple(metric for metric, spec in METRICS.items() if spec["gate"])
# The README table's scored metrics, in policy order.
README_METRICS = tuple(metric for metric, spec in METRICS.items()
                       if spec["scored"])


class BenchError(Exception):
    def __init__(self, message: str, code: int = EXIT_USAGE):
        super().__init__(message)
        self.code = code


def fail(message: str, code: int = EXIT_USAGE) -> None:
    raise BenchError(message, code)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(16 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def read_json(path: Path):
    return read_json_bytes(path)[0]


def read_json_bytes(path: Path) -> tuple[object, bytes]:
    """Parse a JSON document and return it with the exact bytes read.

    Duplicate keys are a malformed document, not a last-wins override: every
    checked-in catalog and artifact is hashed, and a silent overwrite would
    make the digest cover a document the reader never saw.
    """
    try:
        data = path.read_bytes()
    except OSError as error:
        fail(f"cannot read JSON {path}: {error}", EXIT_USAGE)

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                fail(f"{path}: duplicate JSON key {key!r}", EXIT_USAGE)
            result[key] = value
        return result

    try:
        return json.loads(data.decode("utf-8"),
                          object_pairs_hook=unique_object), data
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        fail(f"cannot read JSON {path}: {error}", EXIT_USAGE)


def git_info() -> dict:
    commit = None
    dirty = False
    diff_sha = None
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL).strip())
        if dirty:
            diff = subprocess.check_output(
                ["git", "diff", "--binary", "HEAD"], cwd=ROOT,
                stderr=subprocess.DEVNULL)
            diff_sha = sha256_bytes(diff)
    except (OSError, subprocess.CalledProcessError):
        pass
    return {"commit": commit, "dirty": dirty, "diff_sha256": diff_sha}


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def nvidia_gpus() -> list[dict]:
    query = "index,name,uuid,driver_version,memory.total"
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            text=True, capture_output=True, timeout=10)
        if result.returncode != 0:
            return []
    except (OSError, subprocess.TimeoutExpired):
        return []
    gpus = []
    for line in result.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 5:
            continue
        try:
            gpus.append({
                "index": int(fields[0]),
                "name": fields[1],
                "uuid": fields[2],
                "driver": fields[3],
                "memory_total_mib": int(float(fields[4])),
            })
        except ValueError:
            continue
    return gpus


def visible_gpus(gpus: list[dict]) -> list[dict]:
    """Filter nvidia-smi's physical list by CUDA_VISIBLE_DEVICES."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return gpus
    if not raw.strip():
        return []
    by_index = {str(gpu["index"]): gpu for gpu in gpus}
    by_uuid = {gpu["uuid"]: gpu for gpu in gpus}
    selected = []
    for item in raw.split(","):
        item = item.strip()
        gpu = by_index.get(item) or by_uuid.get(item)
        if gpu is not None and gpu not in selected:
            selected.append(gpu)
    return selected


def hardware_info() -> dict:
    gpus = visible_gpus(nvidia_gpus())
    if not gpus:
        fail("no NVIDIA GPU visible to this process", EXIT_SKIP)
    stable = [{key: gpu[key] for key in
               ("index", "name", "uuid", "driver", "memory_total_mib")}
              for gpu in gpus]
    return {"cpu": cpu_name(),
            "os": f"{platform.system()} {platform.release()}",
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpus": stable}


class _NvmlProcessV1(ctypes.Structure):
    _fields_ = [("pid", ctypes.c_uint), ("usedGpuMemory", ctypes.c_ulonglong)]


class _NvmlProcessV2(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    ]


class NvmlMemory:
    """Process VRAM via NVML; falls back to None when NVML is unavailable."""

    def __init__(self, indices: list[int]):
        self.lib = None
        self.handles = []
        self.indices = []
        self.struct = _NvmlProcessV2
        try:
            self.lib = ctypes.CDLL("libnvidia-ml.so.1")
            if self.lib.nvmlInit_v2() != 0:
                self.lib = None
                return
            self.query = getattr(
                self.lib, "nvmlDeviceGetComputeRunningProcesses_v2", None)
            if self.query is None:
                self.query = self.lib.nvmlDeviceGetComputeRunningProcesses
                self.struct = _NvmlProcessV1
            self.temperature = getattr(self.lib, "nvmlDeviceGetTemperature", None)
            self.clock = getattr(self.lib, "nvmlDeviceGetClockInfo", None)
            self.throttle = getattr(
                self.lib, "nvmlDeviceGetCurrentClocksThrottleReasons", None)
            for index in indices:
                handle = ctypes.c_void_p()
                if self.lib.nvmlDeviceGetHandleByIndex_v2(
                        index, ctypes.byref(handle)) == 0:
                    self.handles.append(handle)
                    self.indices.append(index)
            if not self.handles:
                self.lib = None
        except (OSError, AttributeError):
            self.lib = None

    def _processes(self, handle) -> list[tuple[int, int | None]] | None:
        capacity = 64
        while True:
            count = ctypes.c_uint(capacity)
            buffer = (self.struct * capacity)()
            result = self.query(handle, ctypes.byref(count), buffer)
            # NVML_ERROR_INSUFFICIENT_SIZE: retry with the reported size.
            if result == 7 and count.value > capacity:
                capacity = int(count.value)
                continue
            if result != 0:
                return None
            processes = []
            for index in range(min(int(count.value), capacity)):
                process = buffer[index]
                used = int(process.usedGpuMemory)
                processes.append((int(process.pid),
                                  None if used >= 1 << 63 else used))
            return processes

    def processes(self) -> list[dict] | None:
        if self.lib is None:
            return None
        found = []
        for index, handle in zip(self.indices, self.handles):
            records = self._processes(handle)
            if records is None:
                return None
            for pid, used in records:
                found.append({"gpu_index": index, "pid": pid,
                              "used_bytes": used})
        return found

    def used_bytes(self, pid: int) -> int | None:
        if self.lib is None:
            return None
        total = 0
        found = False
        for handle in self.handles:
            for process_pid, used in self._processes(handle) or []:
                if process_pid == pid:
                    if used is None:
                        return None
                    total += used
                    found = True
        return total if found else None

    def telemetry(self) -> dict:
        """Max GPU temperature and SM clock over all visible devices."""
        if self.lib is None:
            return {}
        temperatures = []
        clocks = []
        throttles = []
        for handle in self.handles:
            value = ctypes.c_uint(0)
            if self.temperature is not None and self.temperature(
                    handle, 0, ctypes.byref(value)) == 0:
                temperatures.append(int(value.value))
            value = ctypes.c_uint(0)
            if self.clock is not None and self.clock(
                    handle, 0, ctypes.byref(value)) == 0:
                clocks.append(int(value.value))
            reasons = ctypes.c_ulonglong(0)
            if self.throttle is not None and self.throttle(
                    handle, ctypes.byref(reasons)) == 0:
                # Bit 0 is NVML_CLOCKS_THROTTLE_REASON_GPU_IDLE; it is not a
                # performance throttle and would otherwise dominate snapshots.
                throttles.append(int(reasons.value) & ~0x1)
        result = {}
        if temperatures:
            result["temperature_c"] = max(temperatures)
        if clocks:
            result["sm_clock_mhz"] = max(clocks)
        if throttles:
            result["throttle"] = 0
            for value in throttles:
                result["throttle"] |= value
        return result


def check_gpu_idle(hardware: dict) -> None:
    nvml = NvmlMemory([gpu["index"] for gpu in hardware["gpus"]])
    busy = nvml.processes()
    if busy is None:
        fail("NVML cannot enumerate compute processes", EXIT_SKIP)
    if busy:
        detail = ", ".join(
            f"gpu {item['gpu_index']} pid {item['pid']} "
            f"({item['used_bytes'] / MIB:.0f} MiB)"
            if item["used_bytes"] is not None
            else f"gpu {item['gpu_index']} pid {item['pid']} (unknown MiB)"
            for item in busy)
        fail(f"GPU is busy: {detail}", EXIT_NOISY)


def probe_hardware(backend: str) -> dict | None:
    if backend != "cuda":
        return None
    hardware = hardware_info()
    check_gpu_idle(hardware)
    return hardware


def process_rss_kb(pid: int) -> int | None:
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8",
                  errors="replace") as status:
            for line in status:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return None


def process_tree_pids(root_pid: int) -> set[int]:
    """The root process and every descendant currently visible in /proc."""
    found: set[int] = set()
    stack = [root_pid]
    while stack:
        pid = stack.pop()
        if pid in found:
            continue
        found.add(pid)
        try:
            tasks = list(Path(f"/proc/{pid}/task").iterdir())
        except OSError:
            continue
        for task in tasks:
            try:
                text = (task / "children").read_text(encoding="utf-8",
                                                     errors="replace")
            except OSError:
                continue
            for token in text.split():
                try:
                    stack.append(int(token))
                except ValueError:
                    pass
    return found


class ProcessMemorySampler:
    """Peak VRAM and host RSS for one process tree, sampled in a thread.

    `nvml` attributes GPU bytes per PID; host RSS sums /proc VmHWM/VmRSS over
    the tree so a forked worker's memory is not missed. Sampling starts with
    an immediate snapshot (the server has already loaded its model when the
    sampler starts) and again on stop, so short bursts keep their peak.
    """

    def __init__(self, pid: int, nvml: NvmlMemory | None,
                 interval_s: float = 0.1):
        self.pid = pid
        self.nvml = nvml
        self.interval_s = interval_s
        self.peak_device_bytes: int | None = None
        self.max_rss_kb: int | None = None
        self.samples = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._result: dict | None = None

    def sample_once(self) -> None:
        pids = process_tree_pids(self.pid)
        device = None
        if self.nvml is not None:
            processes = self.nvml.processes()
            if processes is not None:
                total = 0
                found = False
                unknown = False
                for item in processes:
                    if item["pid"] not in pids:
                        continue
                    if item["used_bytes"] is None:
                        unknown = True
                    else:
                        total += item["used_bytes"]
                        found = True
                if found and not unknown:
                    device = total
        rss = None
        for pid in pids:
            value = process_rss_kb(pid)
            if value is not None:
                rss = value if rss is None else rss + value
        with self._lock:
            if device is not None:
                self.peak_device_bytes = (
                    device if self.peak_device_bytes is None
                    else max(self.peak_device_bytes, device))
            if rss is not None:
                self.max_rss_kb = (rss if self.max_rss_kb is None
                                   else max(self.max_rss_kb, rss))
            self.samples += 1

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.sample_once()

    def start(self) -> "ProcessMemorySampler":
        self.sample_once()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict:
        if self._result is not None:
            return self._result
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self.sample_once()
        with self._lock:
            self._result = {
                "peak_device_bytes": self.peak_device_bytes,
                "max_rss_kb": self.max_rss_kb,
                "samples": self.samples,
            }
        return self._result


def memory_sampler(pid: int, hardware: dict | None = None
                   ) -> ProcessMemorySampler:
    """Start a peak-VRAM/RSS sampler for a server pid on the visible GPUs."""
    indices = [gpu["index"] for gpu in (hardware or {}).get("gpus", [])]
    return ProcessMemorySampler(pid, NvmlMemory(indices)).start()


def binary_build_info(binary: Path) -> dict:
    """Ask an engine binary which commit it was built from.

    A build tree that was never rebuilt after a commit reports the older
    commit, which is exactly the stale-binary case the gate must refuse.
    Binaries that predate the stamp (or a foreign executable) answer nothing;
    the fields stay null and the gate treats that as unattested.
    """
    result = {"build_commit": None, "build_dirty": None}
    try:
        completed = subprocess.run(
            [str(binary), "--build-info"], text=True, capture_output=True,
            timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return result
    if completed.returncode != 0:
        return result
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError:
        return result
    errors = schema_errors(payload, BUILD_SCHEMA_PATH, "build-info")
    if errors:
        return result
    result["build_commit"] = payload["commit"]
    result["build_dirty"] = payload["dirty"]
    return result


def build_info(cli: Path, build_dir: Path | None) -> dict:
    info = {
        "cli_path": str(cli),
        "cli_sha256": sha256_file(cli),
        "cmake_build_type": None,
        "cuda_arch": None,
        "compiler": None,
    }
    info.update(binary_build_info(cli))
    cache = (build_dir or cli.resolve().parents[1]) / "CMakeCache.txt"
    if cache.is_file():
        values = {}
        for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line or line.startswith(("#", "//")) or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.split(":", 1)[0]] = value
        info["cmake_build_type"] = values.get("CMAKE_BUILD_TYPE")
        info["cuda_arch"] = values.get("CMAKE_CUDA_ARCHITECTURES")
        info["compiler"] = values.get("CMAKE_CXX_COMPILER")
    return info


def attestation_mismatch(build: dict, code: dict) -> str | None:
    """Why an engine binary cannot be attributed to the code it measured.

    `build_commit` is what the binary reports it was compiled from, `code` is
    the tree the readout claims. A build tree that was never rebuilt after a
    commit reports the older commit; a binary built from uncommitted sources
    reports dirty. Both are unmeasurable as a candidate for the current tree.
    """
    built = build.get("build_commit")
    if built is None:
        return "engine binary does not report its build commit"
    if build.get("build_dirty") and not code.get("dirty"):
        return "engine binary was built from a dirty tree"
    if built != code.get("commit"):
        return f"engine binary is built from {built[:12]}, " \
               f"not {(code.get('commit') or 'nogit')[:12]}"
    return None


def _open(url: str, timeout: float, body: bytes | None,
          headers: dict | None):
    request = urllib.request.Request(
        url, data=body, method="POST" if body is not None else "GET",
        headers=headers or {})
    return urllib.request.urlopen(request, timeout=timeout)


# The response headers stay urllib's case-insensitive message, so a caller can
# read the media type whatever spelling the server used.
def http_response(url: str, timeout: float, body: bytes | None = None,
                  headers: dict | None = None
                  ) -> tuple[int, http.client.HTTPMessage, bytes]:
    try:
        with _open(url, timeout, body, headers) as response:
            return response.status, response.headers, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.headers, error.read()


def http_request(url: str, timeout: float, body: bytes | None = None,
                 headers: dict | None = None) -> tuple[int, bytes]:
    status, _, response = http_response(url, timeout, body, headers)
    return status, response


# How often a concurrent readout samples /stats through one reused connection.
# The quantity is a plateau lasting seconds, so the cadence only has to sample
# it, not trace it.
CONCURRENCY_SAMPLE_INTERVAL_S = 0.05
# Firing every request on one barrier needs a moment for the last thread to
# reach it; a wider spread would turn a burst into a stagger.
CONCURRENCY_BARRIER_TIMEOUT_S = 60
# The burst the readouts drive must fit the server's queue, or the extra
# requests are refused (503) and the burst measures shedding instead of
# queueing. This is the engine's default --max-queued; a run that shrinks the
# queue has to say so (server_bench checks the pair).
CONCURRENCY_MAX = 16
# Mirrors the engine's --max-connections bound, which is also its --max-queued
# bound: one task per connection means a deeper queue can never fill.
SERVER_MAX_QUEUED_LIMIT = 4096


# The two servers report their executor shape in different places: the engine's
# /stats JSON has queue_depth/active, while llama-server exposes the same pair
# only as Prometheus gauges (and only with --metrics). A burst names the source
# it can read instead of pretending the other one has no shape at all.
STATS_QUEUE, STATS_ACTIVE = "queue_depth", "active"
METRIC_PROCESSING = "llamacpp:requests_processing"
METRIC_DEFERRED = "llamacpp:requests_deferred"


def gauge_snapshot(sock: socket.socket, source: str) -> tuple[int, int] | None:
    """`(queue depth, active)` from one snapshot on an already-open connection.

    None when the body does not carry both gauges: a server that exposes
    neither says nothing about how it schedules, and zeros would claim a
    measurement that was never made.
    """
    if source == "stats":
        stats = json_get_reused(sock, "/stats")
        if STATS_QUEUE not in stats or STATS_ACTIVE not in stats:
            return None
        return int(stats[STATS_QUEUE]), int(stats[STATS_ACTIVE])
    sock.sendall(b"GET /metrics HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    response = http.client.HTTPResponse(sock)
    response.begin()
    values = {}
    for line in response.read().decode("utf-8", "replace").splitlines():
        name, _, value = line.partition(" ")
        if name in (METRIC_PROCESSING, METRIC_DEFERRED):
            try:
                values[name] = int(float(value))
            except ValueError:
                return None
    if METRIC_PROCESSING not in values or METRIC_DEFERRED not in values:
        return None
    return values[METRIC_DEFERRED], values[METRIC_PROCESSING]


class BurstResult(NamedTuple):
    samples: list[dict]
    burst_wall_s: float
    peaks: dict

    @property
    def requests_per_s(self) -> float:
        return len(self.samples) / self.burst_wall_s


def latency_stats(rows: list[dict]) -> dict:
    """The per-request latency decomposition every burst summary builds on.

    A quantity the transport did not carry stays present with n=0 (median_mad's
    null), never a fabricated zero. `max_queue_ms` is null only when no row has
    a queue measurement; `queued` counts the measured rows that actually waited.
    """
    queues = [(row.get("timings") or {}).get("queue_ms") for row in rows]
    measured = [value for value in queues if value is not None]
    return {
        "wall_s": median_mad([row["wall_s"] for row in rows]),
        "max_wall_s": max((row["wall_s"] for row in rows), default=None),
        # A JSON burst has no arrival clock: `median_mad` drops the missing
        # samples and reports n=0 rather than a measurement never made.
        "ttft_s": median_mad([row.get("ttft_s") for row in rows]),
        "itl_ms": median_mad([row.get("itl_ms") for row in rows]),
        "queue_ms": median_mad(measured),
        "max_queue_ms": max(measured) if measured else None,
        "queued": sum(1 for value in measured if value > 0),
    }


# Every concurrent readout records the same measurement; a module adds only the
# fields its own server can report. A server that exposes no executor gauges
# reports null there rather than zeros, which would claim a measurement that
# was never made.
def burst_summary(result: BurstResult, stats: dict | None = None) -> dict:
    """The shared burst record; callers that already priced the samples pass
    their `latency_stats` so the decomposition is not computed twice."""
    stats = latency_stats(result.samples) if stats is None else stats
    shaped = result.peaks["source"] is not None
    return {
        "requests": len(result.samples),
        "wall_s": stats["wall_s"],
        "max_wall_s": stats["max_wall_s"],
        "burst_wall_s": result.burst_wall_s,
        "requests_per_s": result.requests_per_s,
        "ttft_s": stats["ttft_s"],
        "peak_active": result.peaks["max_active"] if shaped else None,
        "overlap_samples": result.peaks["overlap"] if shaped else None,
        "stats_samples": result.peaks["samples"] if shaped else None,
        "sample_interval_s": CONCURRENCY_SAMPLE_INTERVAL_S if shaped else None,
        "gauge_source": result.peaks["source"],
    }


def request_results(payload: dict) -> list[dict]:
    """The per-result objects of a request that may answer with one or many.

    `/generate` answers with one result object, or `{"results": [...]}` once
    `n > 1`; a batch `/score` always wraps its continuations. One reader for
    both shapes: a caller that needs the samples must not care which it got.
    """
    results = payload.get("results")
    return results if results is not None else [payload]


def json_get_reused(sock: socket.socket, path: str) -> dict:
    """GET `path` on an already-open connection and parse the JSON body.

    Readouts that sample while requests are in flight must not open a
    connection per sample: each accept costs the server a thread and a
    `max_connections` slot, which perturbs the queueing being measured.
    """
    sock.sendall(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".encode())
    response = http.client.HTTPResponse(sock)
    response.begin()
    return parse_json_body(response.read(), f"{path} response")


def burst_json_sample(url: str, timeout_s: float, body: bytes,
                      field: str = "tokens") -> dict:
    """One burst request over the JSON client.

    `field` names the per-result array the client keeps: generated tokens for
    /generate, logprobs (one list per scored row) for /score. `streams` then
    holds one such list per result, so a group request (`n>1`) is priced sample
    by sample instead of by a sum that could hide a short or missing sample.
    The server timings ride along so a mixed-class summary can price work.
    """
    wall_s, payload = http_json(url, timeout_s, body)
    timings = payload.get("timings") or {}
    # llama-server reports no queue_ms; only the engine's own readout has a
    # server-side decomposition to compare.
    return {"wall_s": wall_s, "timings": timings,
            "streams": [result.get(field) or []
                        for result in request_results(payload)]}


def burst_stream_sample(url: str, timeout_s: float, body: bytes) -> dict:
    """One burst request over SSE, with the token-arrival clock it carries."""
    result = instinct_stream(url, timeout_s, body)
    gaps = token_gaps_ms(result.token_times)
    return {"wall_s": result.wall_s, "ttft_s": result.ttft_s,
            "finish_reason": result.finish_reason,
            "timings": result.timings,
            # Only the median crosses into the artifact; the request runs on
            # the burst's critical path, so skip median_mad's extra passes.
            "itl_ms": statistics.median(gaps) if gaps else None,
            "streams": [result.tokens]}


@dataclasses.dataclass(frozen=True)
class BurstRequest:
    """One request in a burst: its endpoint, payload and result reader.

    `label` travels to the sample instead of being inferred from list position:
    samples finish in completion order, so a caller that attributes per traffic
    class after the fact would zip the wrong request to the wrong row.
    """
    path: str
    body: bytes
    client: Callable = burst_json_sample
    label: str = ""


def run_burst(port: int, requests: list[BurstRequest],
              request_timeout_s: float,
              gauge: str | None = "stats") -> BurstResult:
    """Launch every request at once and sample the executor while they run.

    Shared by the server_bench readout and the instinct-vs-llama comparison, so
    both measure concurrency the same way. Each request carries its own client:
    a burst may mix transports and endpoints (a streamed /generate next to a
    JSON /score), and the sample keeps the request's traffic-class label.
    """
    start = threading.Barrier(len(requests),
                              timeout=CONCURRENCY_BARRIER_TIMEOUT_S)
    stop = threading.Event()
    samples: list[dict] = []
    spans: list[tuple[float, float]] = []
    peaks = {"max_depth": 0, "max_active": 0, "overlap": 0, "samples": 0,
             "source": gauge}
    errors: list[str] = []

    def sample(sock: socket.socket) -> None:
        while not stop.is_set():
            try:
                gauges = gauge_snapshot(sock, gauge)
            except (OSError, BenchError):
                return  # the server closed the connection out from under us
            if gauges is None:
                peaks["source"] = None
                return
            depth, active = gauges
            peaks["max_depth"] = max(peaks["max_depth"], depth)
            peaks["max_active"] = max(peaks["max_active"], active)
            peaks["overlap"] += active > 1
            peaks["samples"] += 1
            if stop.wait(CONCURRENCY_SAMPLE_INTERVAL_S):
                return

    def drive(request: BurstRequest) -> None:
        try:
            start.wait()  # every request is in flight at once, not staggered
        except threading.BrokenBarrierError as error:
            errors.append(f"burst barrier: {error}")
            return
        started = time.monotonic()
        try:
            sample_row = request.client(
                f"http://127.0.0.1:{port}{request.path}", request_timeout_s,
                request.body)
        except (OSError, BenchError) as error:
            # A worker thread cannot fail the run; collect and report once.
            errors.append(f"burst request: {error}")
            return
        samples.append({**sample_row, "label": request.label})
        spans.append((started, time.monotonic()))

    watcher = None
    if gauge is not None:
        stats_sock = socket.create_connection(("127.0.0.1", port),
                                              timeout=request_timeout_s)
        watcher = threading.Thread(target=sample, name="burst-gauges",
                                   args=(stats_sock,), daemon=True)
        watcher.start()
    threads = [threading.Thread(target=drive, name=f"burst-{index}",
                                args=(request,), daemon=True)
               for index, request in enumerate(requests)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    stop.set()
    if watcher is not None:
        watcher.join()
        stats_sock.close()
    if errors:
        fail(errors[0], EXIT_PARTIAL)
    # Barrier release to last completion: the aggregate the burst achieved.
    wall_s = max(end for _, end in spans) - min(begin for begin, _ in spans)
    return BurstResult(samples, wall_s, peaks)


# Sends a request (GET when body is None, POST otherwise), checks the status,
# and returns (wall_s, parsed JSON). The wall clock stops before parsing so
# client work is not charged to the readout.
def http_json(url: str, timeout: float, body: bytes | None = None,
              headers: dict | None = None) -> tuple[float, dict]:
    started = time.monotonic()
    try:
        status, response = http_request(url, timeout, body, headers)
    except (OSError, http.client.HTTPException) as error:
        fail(f"{url} request failed: {error}", EXIT_PARTIAL)
    wall_s = time.monotonic() - started
    if status != 200:
        fail(f"{url} returned {status}: {response[:200]!r}", EXIT_PARTIAL)
    return wall_s, parse_json_body(response, url)


def server_model_info(port: int, timeout_s: float) -> dict:
    """The server's own `/model` answer: what it serves and the caps it advertises.

    One reader for the gate and the readout, so both describe the server from
    the same payload instead of each deciding how to fetch it.
    """
    _, payload = http_json(f"http://127.0.0.1:{port}/model", timeout_s)
    return payload


def positive_cap(model: dict, key: str) -> int | None:
    """A `/model` cap that must be a positive integer, or None if malformed."""
    value = model.get(key)
    return value if type(value) is int and value > 0 else None


# Yields (arrival, payload) for each server-sent event. The arrival timestamp
# is taken before JSON decoding so TTFT/wall are not charged client parse time.
# Both the token-ID server and llama.cpp use `data:` lines.
def http_sse(url: str, timeout: float, body: bytes,
             headers: dict | None = None):
    try:
        with _open(url, timeout, body, headers) as response:
            for line in response:
                arrival = time.monotonic()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data:
                    yield arrival, parse_json_body(data, "SSE event")
    except urllib.error.HTTPError as error:
        fail(f"{url} returned {error.code}: {error.read()[:200]!r}",
             EXIT_PARTIAL)
    except (OSError, http.client.HTTPException) as error:
        fail(f"{url} stream failed: {error}", EXIT_PARTIAL)


class StreamResult(NamedTuple):
    wall_s: float
    ttft_s: float | None
    tokens: list[int]
    finish_reason: str | None
    timings: dict
    speculative_drafts: int | None = None
    speculative_accepted: int | None = None
    # Arrival time of each token from the request start, so a caller can price
    # inter-token latency without re-reading the transport.
    token_times: tuple[float, ...] = ()


# Folds the token-ID server's /generate SSE stream into one request result.
def instinct_stream(url: str, timeout: float, body: bytes) -> StreamResult:
    started = time.monotonic()
    last_arrival = started
    tokens = []
    token_times = []
    ttft_s = None
    finish_reason = None
    timings = {}
    drafts = None
    accepted = None
    for arrival, payload in http_sse(url, timeout, body):
        last_arrival = arrival
        if "error" in payload:
            fail(f"stream error: {payload['error']}", EXIT_PARTIAL)
        if "token" in payload:
            elapsed = arrival - started
            if ttft_s is None:
                ttft_s = elapsed
            tokens.append(payload["token"])
            token_times.append(elapsed)
        if "finish_reason" in payload:
            finish_reason = payload["finish_reason"]
            timings = payload.get("timings") or {}
            drafts = payload.get("speculative_drafts")
            accepted = payload.get("speculative_accepted")
    if finish_reason is None or not timings:
        fail("stream ended without finish and timings", EXIT_PARTIAL)
    return StreamResult(last_arrival - started, ttft_s, tokens, finish_reason,
                        timings, drafts, accepted, tuple(token_times))


def token_gaps_ms(token_times) -> list[float]:
    """Arrival gaps between consecutive tokens, in milliseconds."""
    return [(later - earlier) * 1000.0
            for earlier, later in itertools.pairwise(token_times)]


def log_tail(log_path, limit: int = 800) -> str:
    try:
        with open(log_path, "rb") as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            stream.seek(max(0, size - limit))
            data = stream.read()
        return data.decode("utf-8", errors="replace").replace(
            "\n", " ").strip()
    except OSError:
        return ""


def wait_health(port: int, deadline_s: float, process, log_path: str) -> None:
    deadline = time.monotonic() + deadline_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            fail(f"server exited before health: {log_tail(log_path)}",
                 EXIT_SKIP)
        try:
            status, _ = http_request(f"http://127.0.0.1:{port}/health", 1.0)
            if status == 200:
                if process.poll() is not None:
                    fail("server exited after health", EXIT_SKIP)
                return
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(0.25)
    fail(f"server on port {port} did not become healthy: {log_tail(log_path)}",
         EXIT_SKIP)


def parse_json_body(body: bytes, what: str) -> dict:
    try:
        return json.loads(body)
    except json.JSONDecodeError as error:
        fail(f"invalid {what} JSON: {error}", EXIT_PARTIAL)


# Starts a server with its output in a temp log and waits for /health. Returns
# (process, log_path); the caller owns both and must call stop_server().
def start_server(command: list[str], port: int, startup_timeout_s: float,
                 log_prefix: str):
    log = tempfile.NamedTemporaryFile(prefix=log_prefix, suffix=".log",
                                      delete=False)
    child_env = os.environ.copy()
    child_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    with log:
        process = subprocess.Popen(command, stdout=log,
                                   stderr=subprocess.STDOUT, env=child_env)
    try:
        wait_health(port, startup_timeout_s, process, log.name)
    except BaseException:
        stop_server(process)
        raise
    return process, log.name


# Waits for a server that was already signalled to exit, SIGKILLing it after
# `timeout_s`. Returns the exit code, or None when it had to be killed.
def wait_exit(process, timeout_s: float = 30) -> int | None:
    try:
        return process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        return None


# Stops a server a harness owns. Returns its exit code (None if killed). Only
# signals a running process: the server treats a second SIGTERM as "exit now",
# so a redundant terminate would cut a drain short.
def stop_server(process, timeout_s: float = 30) -> int | None:
    if process.poll() is not None:
        return process.returncode
    process.terminate()
    return wait_exit(process, timeout_s)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def load_suite(path: Path) -> dict:
    data = read_json(path)
    if data.get("schema") != SUITE_SCHEMA:
        fail(f"unsupported suite schema: {data.get('schema')}")
    for key in ("id", "version", "measurement", "cases", "tiers", "promotion"):
        if key not in data:
            fail(f"suite is missing {key}")
    min_score = data["promotion"].get("min_score")
    if not isinstance(min_score, (int, float)) or min_score <= 0:
        fail("suite promotion.min_score must be positive")
    measurement = data["measurement"]
    if measurement.get("kind") != "cold-process":
        fail("suite measurement.kind must be cold-process")
    if not isinstance(measurement.get("warmup"), int) or measurement["warmup"] < 0:
        fail("suite measurement.warmup must be a non-negative integer")
    if not isinstance(data["cases"], dict) or not data["cases"]:
        fail("suite has no case catalog")
    if not isinstance(data["tiers"], dict) or not data["tiers"]:
        fail("suite has no tiers")
    for case_id, case in data["cases"].items():
        if not isinstance(case, dict) or "prompt" not in case:
            fail(f"case {case_id} is missing prompt")
        if not isinstance(case.get("decode_steps"), int) or case["decode_steps"] <= 0:
            fail(f"case {case_id} has invalid decode_steps")
        if "promote" not in case or "gate" not in case:
            fail(f"case {case_id} must set gate and promote")
        if not isinstance(case["gate"], bool) or not isinstance(case["promote"], bool):
            fail(f"case {case_id} gate/promote must be booleans")
        validate_prompt(case["prompt"])
    for tier, spec in data["tiers"].items():
        if not isinstance(spec.get("reps"), int) or spec["reps"] <= 0:
            fail(f"tier {tier} has invalid reps")
        if not isinstance(spec.get("promotion"), bool):
            fail(f"tier {tier} must set promotion")
        ids = spec.get("cases")
        if not isinstance(ids, list) or not ids:
            fail(f"tier {tier} has no cases")
        if len(set(ids)) != len(ids):
            fail(f"tier {tier} has duplicate case ids")
        for case_id in ids:
            if case_id not in data["cases"]:
                fail(f"tier {tier} references unknown case {case_id}")
    if "parity" not in data:
        data["parity"] = {kind: [] for kind in PARITY_KINDS}
    for kind, entries in data["parity"].items():
        for entry in entries:
            if not isinstance(entry, dict) or "prompt" not in entry:
                fail(f"{kind} parity entry {entry.get('id')} is missing prompt")
            validate_prompt(entry["prompt"])
            if not isinstance(entry.get("gate", True), bool):
                fail(f"{kind} parity entry {entry.get('id')} has invalid gate")
            if kind in ("generation", "server"):
                if (not isinstance(entry.get("n_tokens"), int)
                        or entry["n_tokens"] <= 0):
                    fail(f"{kind} parity entry {entry.get('id')} has invalid "
                         f"n_tokens")
            if kind == "server":
                if (not isinstance(entry.get("prefill_chunk"), int)
                        or entry["prefill_chunk"] <= 0):
                    fail(f"server parity entry {entry.get('id')} has invalid "
                         f"prefill_chunk")
                if "score" in entry:
                    validate_score(entry.get("id"), entry["score"])
                if "samples" in entry:
                    validate_samples(entry.get("id"), entry["samples"])
                if "cache" in entry:
                    validate_cache(entry.get("id"), entry["cache"])
        if entries and not any(entry.get("gate", True) for entry in entries):
            fail(f"{kind} parity has no gate entry")
    return data


def effective_cases(suite: dict, tier: str) -> list[dict]:
    try:
        ids = suite["tiers"][tier]["cases"]
    except KeyError:
        fail(f"unknown tier: {tier}")
    cases = []
    for case_id in ids:
        case = dict(suite["cases"][case_id])
        case["id"] = case_id
        cases.append(case)
    return cases


def tier_digest(suite: dict, tier: str) -> str:
    payload = {
        "measurement": suite["measurement"],
        "reps": suite["tiers"][tier]["reps"],
        "promotion": suite["tiers"][tier]["promotion"],
        "min_score": suite["promotion"]["min_score"],
        "cases": effective_cases(suite, tier),
    }
    return sha256_bytes(canonical_json(payload))


def parity_digest(suite: dict) -> str:
    return sha256_bytes(canonical_json(suite.get("parity", {})))


# Embedded server_parity readout for a parity entry. Embedding the artifact
# keeps parity.json self-contained (and inside its hash), and it is typed by its
# own contract so shape drift in the harness cannot be stored unread. A present
# artifact must agree with the process verdict; a passing entry must have one,
# otherwise the readout silently degrades to an exit code. A failing entry may
# lack one (the harness died before writing), and the exit-code cause survives.
# validate_parity re-types embedded documents on every read, so this is the
# write-time gate for the same contract.
def parity_artifact(path: Path, status: str):
    if not path.is_file():
        return None, ("server entry produced no parity artifact"
                      if status == "pass" else None)
    try:
        artifact = read_json(path)
    except BenchError:
        return None, f"cannot read parity artifact {path}"
    if not isinstance(artifact, dict):
        return None, "parity artifact is not an object"
    errors = schema_errors(artifact, SERVER_PARITY_SCHEMA_PATH, "server parity")
    if errors:
        return None, "server parity schema errors: " + "; ".join(errors[:3])
    if artifact["status"] != status:
        return None, "parity artifact status differs from the entry"
    return artifact, None


# Structured result of one parity entry: the metrics the entry was decided on
# (logits: max error, KL, top-1 margin, top-k overlap; tokens: matched prefix)
# instead of only an exit code. A passing entry must have one -- otherwise the
# readout silently degrades to an exit code. A failing entry may lack it (the
# tool died before comparing), and the exit-code cause must survive.
def compare_report(path: Path, status: str, kind: str):
    if not path.is_file():
        return None, (f"{kind} entry produced no compare report"
                      if status == "pass" else None)
    try:
        report = read_json(path)
    except BenchError:
        return None, f"cannot read compare report {path}"
    errors = schema_errors(report, COMPARE_SCHEMA_BY_KIND[kind], "compare")
    if errors:
        return None, "compare report schema errors: " + "; ".join(errors[:3])
    if report["ok"] != (status == "pass"):
        return None, "compare report verdict differs from the entry"
    return report, None


def validate_prompt(prompt: dict) -> None:
    kind = prompt.get("kind")
    if kind == "range":
        if int(prompt.get("start", 1)) < 0 or int(prompt.get("count", 0)) <= 0:
            fail("prompt range must have start >= 0 and count > 0")
        return
    if kind == "tokens":
        tokens = prompt.get("tokens", [])
        if not tokens or any(int(token) < 0 for token in tokens):
            fail("explicit prompt tokens must be non-negative")
        return
    fail(f"unknown prompt kind: {kind}")


def validate_score(entry_id, score) -> None:
    continuations = (score.get("continuations")
                     if isinstance(score, dict) else None)
    if not isinstance(continuations, list) or len(continuations) < 2:
        fail(f"server parity entry {entry_id} needs >= 2 score continuations")
    for continuation in continuations:
        validate_prompt(continuation)


# Optional truncation knobs for the samples leg. Penalties and logit bias are
# excluded: --tokens-out applies them to its greedy dump, so sharing the CLI
# process would change the transport reference. Both encoders (HTTP query and
# CLI flags) derive their names from this tuple.
SAMPLING_KEYS = ("top_k", "top_p", "min_p", "typical_p")

def validate_samples(entry_id, samples) -> None:
    if not isinstance(samples, dict):
        fail(f"server parity entry {entry_id} has invalid samples")
    unknown = sorted(set(samples) - {"n", "temperature", "seed", *SAMPLING_KEYS})
    if unknown:
        fail(f"server parity entry {entry_id} has unsupported samples keys "
             f"{unknown}; penalties/logit_bias are not in this leg")
    if not isinstance(samples.get("n"), int) or samples["n"] < 2:
        fail(f"server parity entry {entry_id} needs samples.n >= 2")
    temperature = samples.get("temperature")
    if (not isinstance(temperature, (int, float))
            or isinstance(temperature, bool) or temperature <= 0):
        fail(f"server parity entry {entry_id} needs positive temperature")
    if not isinstance(samples.get("seed"), int) or samples["seed"] < 0:
        fail(f"server parity entry {entry_id} needs a non-negative seed")
    if "top_k" in samples and (not isinstance(samples["top_k"], int)
                               or isinstance(samples["top_k"], bool)
                               or samples["top_k"] < 0):
        fail(f"server parity entry {entry_id} needs samples.top_k >= 0")
    for key, exclusive_low in (("top_p", True), ("min_p", False),
                               ("typical_p", False)):
        if key not in samples:
            continue
        value = samples[key]
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or not 0 <= value <= 1 or (exclusive_low and value == 0)):
            interval = "(0, 1]" if exclusive_low else "[0, 1]"
            fail(f"server parity entry {entry_id} needs samples.{key} in "
                 f"{interval}")


# The gate requires the prompt cache to be enabled so its hit path is covered.
def validate_cache(entry_id, cache) -> None:
    if not isinstance(cache, dict):
        fail(f"server parity entry {entry_id} has invalid cache")
    for key in ("tokens", "entries"):
        if not isinstance(cache.get(key), int) or cache[key] <= 0:
            fail(f"server parity entry {entry_id} needs cache.{key} > 0")


def prompt_tokens(prompt: dict) -> list[int]:
    kind = prompt.get("kind")
    if kind == "range":
        start = int(prompt.get("start", 1))
        count = int(prompt.get("count", 0))
        return list(range(start, start + count))
    if kind == "tokens":
        return [int(token) for token in prompt.get("tokens", [])]
    fail(f"unknown prompt kind: {kind}")


def prompt_bytes(tokens: list[int]) -> bytes:
    return struct.pack(f"<{len(tokens)}i", *tokens)


def range_prompt_tokens(start: int, count: int) -> list[int]:
    return prompt_tokens({"kind": "range", "start": start, "count": count})


def parse_csv_tokens(text: str) -> list[int]:
    return [int(value) for value in text.split(",")]


# Query string shared by /score clients; continuation strings stay plain.
def score_body(tokens_csv: str, continuations: list[str],
               timeout_ms: int | None = None) -> str:
    parts = [f"tokens={tokens_csv}"]
    parts += [f"continuation={continuation}" for continuation in continuations]
    if timeout_ms is not None:
        parts.append(f"timeout_ms={timeout_ms}")
    return "&".join(parts)


def token_csv(tokens: list[int]) -> str:
    return ",".join(str(token) for token in tokens)


def matched_prefix(left: list[int], right: list[int]) -> int:
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right))


# Query string for the internal token-ID /generate endpoint. Values stay plain
# (the server does not percent-decode).
def generate_body(tokens_csv: str, max_new_tokens: int, samples: int,
                  eos: int | None = None, stream: bool = False,
                  speculative: bool = False,
                  temperature: float = 0.0,
                  seed: int | None = None,
                  stop: str | None = None,
                  timeout_ms: int | None = None,
                  sampling: dict | None = None) -> str:
    body = (f"tokens={tokens_csv}&max_new_tokens={max_new_tokens}"
            f"&temperature={temperature:g}&n={samples}")
    if seed is not None:
        body += f"&seed={seed}"
    if eos is not None:
        body += f"&eos={eos}"
    if stop is not None:
        body += f"&stop={stop}"
    if timeout_ms is not None:
        body += f"&timeout_ms={timeout_ms}"
    if stream:
        body += "&stream=1"
    if speculative:
        body += "&speculative=1"
    if sampling is not None:
        for key in SAMPLING_KEYS:
            if key in sampling:
                body += f"&{key}={sampling[key]:g}"
    return body


# kv-cache-config.v1 option shared by the serving harnesses.
def add_kv_cache_config_argument(parser, help_text: str =
                                 "kv-cache-config.v1 JSON passed to instinct-server"):
    parser.add_argument("--kv-cache-config", type=Path, default=None,
                        help=help_text)


def validate_kv_cache_config(parser, path: Path | None) -> None:
    if path is not None and not path.is_file():
        parser.error(f"kv cache config not found: {path}")


def kv_cache_config_command_args(path: Path | None) -> list[str]:
    return [] if path is None else ["--kv-cache-config", str(path)]


def kv_cache_config_text(path: Path | None) -> str | None:
    return None if path is None else path.read_text()


# /generate body shared by parity runs: one greedy sample, EOS disabled so the
# stream length is exactly max_new_tokens.
def parity_generate_body(tokens_csv: str, max_new_tokens: int,
                         stream: bool = False,
                         speculative: bool = False) -> bytes:
    return generate_body(tokens_csv, max_new_tokens, 1, eos=-1,
                         stream=stream, speculative=speculative).encode()


# Group-sampling parity request. EOS stays disabled so every sample is exactly
# max_new_tokens long, which is what lets the harness slice the CLI's
# concatenated dump. `samples` is the suite's samples recipe (n/temperature/
# seed plus optional truncation knobs).
def parity_samples_body(tokens_csv: str, max_new_tokens: int,
                        samples: dict) -> bytes:
    return generate_body(tokens_csv, max_new_tokens, samples["n"], eos=-1,
                         temperature=samples["temperature"],
                         seed=samples["seed"], sampling=samples).encode()


def reuse_covered(prompt_n, cache_n, prompt_tokens: int,
                  reused: int | None) -> bool:
    """The prompt was accounted for, and the cache's share matches the cache.

    `prompt_covered` alone cannot tell a prefix hit from a full re-prefill: both
    cover the prompt, and a driver that reported the whole prompt as forwarded
    on a hit would price a prefill the engine skipped. Where the leg observed
    how much the cache reused (`reused`, None when only the sum is decidable),
    this also requires the cache's share to be exactly that.
    """
    return (prompt_covered(prompt_n, cache_n, prompt_tokens)
            and (reused is None or cache_n == reused))


def prompt_covered(prompt_n, cache_n, prompt_tokens: int) -> bool:
    """Every prompt token was either forwarded or reused from the cache.

    A driver that lost track of what it forwarded reports 0 + 0 and leaves a
    client unable to derive prefill throughput; a group that reports its one
    prompt once per sample overshoots instead. Both are the same rule: the
    numbers must account for the prompt exactly once.

    Counters are type-checked too: `True` is an `int` in Python and would sum
    as 1, but a JSON boolean in a count field is a broken response, not a count.

    `0 + 0` is a broken account here. It is legal only on a response that may
    be cancelled before its prompt is fed, which is `prompt_accounted`'s rule.
    """
    return (type(prompt_n) is int and type(cache_n) is int
            and prompt_n + cache_n == prompt_tokens)


def prompt_accounted(prompt_n, cache_n, prompt_tokens: int,
                     emitted: bool = False) -> bool:
    """A request reports its prompt either in full or not at all.

    A prompt cancelled before its last chunk was fed reports `0 + 0`: the work
    it did forward is not counted, only its time is. A prompt that completed --
    including one adopted wholesale from the cache, or one cancelled after its
    last chunk -- reports the whole thing. Nothing in between is a legal shape,
    so a partial count describes work that cannot be justified either way.

    `emitted` says the response produced output before it was cancelled (a
    token, a logprob, a sample). Output is only produced after the prompt has
    completed, so `0 + 0` is not an honest account then: the whole-prompt
    branch is the only legal shape.

    This is the rule for a leg whose response may legitimately be cancelled.
    Where the leg knows the prompt completed, `prompt_covered` is the stronger
    check and is what those legs use.
    """
    if type(prompt_n) is not int or type(cache_n) is not int:
        return False
    if (prompt_n, cache_n) == (0, 0) and not emitted:
        return True
    return prompt_covered(prompt_n, cache_n, prompt_tokens)


def reuse_accounted(prompt_n, cache_n, prompt_tokens: int, reused: int,
                    emitted: bool = False) -> bool:
    """`prompt_accounted`, plus the cache's share where the response reported one.

    The account is either `0 + 0` (cancelled before its prompt was fed, so
    there is no cache share to compare) or the whole prompt -- and then the
    cache's share must be the reuse the leg's own window moved, exactly as
    `reuse_covered` requires of a request that completed. Without this half a
    cancelled response could report a hit as a full prefill.
    """
    if not prompt_accounted(prompt_n, cache_n, prompt_tokens, emitted):
        return False
    if (prompt_n, cache_n) == (0, 0):
        return True
    return reuse_covered(prompt_n, cache_n, prompt_tokens, reused)


def steps_covered(decode_steps, tokens, drafts=None,
                  speculative: bool = False) -> bool:
    """The response's decode counter agrees with the work it described.

    The terminal token is sampled from the current logits, not decoded, so a
    completed stream forwarded one step per token but the last. A server that
    reports its budget instead describes decodes it never ran, which a
    benchmark would read as cheaper work than really happened.

    Speculative decode reports draft attempts instead, which the same response
    counts separately; `speculative` selects that unit, and a response that
    omits the count it was supposed to report fails rather than falling back
    to the plain rule -- the two counters come from the same loop, so they can
    only agree or be absent together.
    """
    if speculative:
        return (isinstance(decode_steps, int) and isinstance(drafts, int)
                and decode_steps == drafts)
    return isinstance(decode_steps, int) and decode_steps == len(tokens) - 1


def draft_counters_covered(drafts, accepted, speculative: bool,
                           attempts_expected: bool = True) -> bool:
    """The draft counters belong to the driver that was asked for, and are sane.

    Only the MTP driver publishes them, so a plain request that reports either
    ran the wrong one; token equality alone cannot prove it ran the right one,
    since a server that ignored `speculative=1` would also replay greedy. A
    speculative request must therefore report both, with no more accepted
    drafts than the attempts that produced them, and at least one attempt --
    a zero-attempt run describes work the driver never did. `attempts_expected`
    is false for a response that ended before its first attempt (a deadline
    firing inside prefill), where zero attempts is the only honest count.
    """
    if not speculative:
        return drafts is None and accepted is None
    if type(drafts) is not int or type(accepted) is not int:
        return False
    if not attempts_expected:
        return drafts == 0 and accepted == 0
    return drafts > 0 and 0 <= accepted <= drafts


def mtp_reported(model: dict) -> bool | None:
    """The `/model` MTP claim, or None when the field is not a boolean.

    A missing or non-boolean field is the server failing its `/model` contract,
    while an explicit false is a model without a draft head; the callers report
    the two differently.
    """
    mtp = model.get("mtp")
    return mtp if type(mtp) is bool else None


# One sample row of the server-vs-llama comparison readout. The schema and the
# harness tests both read this shape, so it is produced in one place. `cache_n`
# is kept beside `prompt_n` so the comparison can hold each sample to
# `reuse_covered`: its prefill rate prices `prompt_n` alone.
def server_compare_row(tokens: list[int], finish_reason, wall_s: float,
                       ttft_s, timings: dict,
                       decode_steps: int | None) -> dict:
    return {
        "tokens": tokens,
        "finish_reason": finish_reason,
        "wall_s": wall_s,
        "ttft_s": ttft_s,
        "prompt_n": timings.get("prompt_n"),
        "cache_n": timings.get("cache_n"),
        "prompt_ms": timings.get("prompt_ms"),
        "predicted_n": timings.get("predicted_n"),
        "predicted_ms": timings.get("predicted_ms"),
        "decode_steps": decode_steps,
    }


# The comparison's headline record: which prompts reproduced every greedy token
# and whether each leg sampled the same tokens across its reps. A measurement,
# not a verdict -- docs/design/19 keeps the cross-engine threshold OPEN.
def server_compare_match(cases: list[dict],
                         max_new_tokens: int) -> dict:
    return {
        "max_new_tokens": max_new_tokens,
        "full_match_prompts": [case["prompt_tokens"] for case in cases
                               if case["matched_prefix"] == max_new_tokens],
        "deterministic": all(case[leg]["streams_deterministic"]
                             for case in cases
                             for leg in ("instinct", "llama")),
    }


def median_mad(values: list[float]) -> dict:
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return {"median": None, "mad": None, "n": 0}
    median = statistics.median(clean)
    deviations = [abs(value - median) for value in clean]
    return {
        "median": median,
        "mad": 1.4826 * statistics.median(deviations),
        "n": len(clean),
    }


def tokens_per_s(count: float, milliseconds: float) -> float | None:
    return None if milliseconds <= 0 else 1000.0 * count / milliseconds


def model_sha256(model: Path, cache_path: Path = MODEL_HASH_CACHE) -> str:
    try:
        stat = model.stat()
        key = str(model.resolve())
        cache = read_json(cache_path) if cache_path.is_file() else {}
        if not isinstance(cache, dict):
            cache = {}
        entry = cache.get(key)
        if entry and entry.get("size") == stat.st_size and entry.get(
                "mtime_ns") == stat.st_mtime_ns:
            return entry["sha256"]
    except (OSError, BenchError):
        cache = {}
        key = str(model)
    digest = sha256_file(model)
    try:
        cache[key] = {"size": model.stat().st_size,
                      "mtime_ns": model.stat().st_mtime_ns, "sha256": digest}
        write_json(cache_path, cache)
    except OSError:
        pass
    return digest


def make_run_id(commit: str | None) -> str:
    return f"{utc_stamp()}-{(commit or 'nogit')[:12]}-{secrets.token_hex(3)}"


_SCHEMA_CACHE = {}


def _schema(path: Path) -> dict:
    schema = _SCHEMA_CACHE.get(path)
    if schema is None:
        schema = read_json(path)
        _SCHEMA_CACHE[path] = schema
    return schema


def schema_errors(payload, schema_path: Path, label: str) -> list[str]:
    errors: list[str] = []
    _validate(payload, _schema(schema_path), label, errors)
    return errors


def _validate_doc(payload, schema_path: Path, label: str,
                  code: int = EXIT_USAGE) -> None:
    errors = schema_errors(payload, schema_path, label)
    if errors:
        fail(f"{label} schema errors: " + "; ".join(errors[:5]), code)


def validate_benchmark(payload: dict) -> None:
    _validate_doc(payload, BENCH_SCHEMA_PATH, "benchmark")


def validate_server_compare(payload: dict) -> None:
    _validate_doc(payload, SERVER_COMPARE_SCHEMA_PATH, "server compare",
                  EXIT_PARTIAL)


def validate_manifest(manifest: dict) -> None:
    _validate_doc(manifest, MANIFEST_SCHEMA_PATH, "manifest", EXIT_PARTIAL)


def validate_parity(payload: dict) -> None:
    _validate_doc(payload, PARITY_SCHEMA_PATH, "parity", EXIT_PARTIAL)
    # Each embedded document is a versioned contract of its own, so it is typed
    # at every read of parity.json (the gate and the store), not only where
    # command_parity writes it.
    for entry in payload.get("entries", []):
        report = entry.get("compare")
        if report is not None:
            schema = COMPARE_SCHEMA_BY_KIND.get(entry.get("kind"))
            if schema is None:
                fail(f"parity {entry.get('id')} kind {entry.get('kind')!r} has "
                     "no compare contract", EXIT_PARTIAL)
            errors = schema_errors(report, schema, "compare")
            if errors:
                fail(f"parity {entry.get('id')} compare schema errors: " +
                     "; ".join(errors[:3]), EXIT_PARTIAL)
        artifact = entry.get("artifact")
        if artifact is None:
            continue
        errors = schema_errors(artifact, SERVER_PARITY_SCHEMA_PATH,
                               "server parity")
        if errors:
            fail(f"parity {entry.get('id')} server parity schema errors: " +
                 "; ".join(errors[:3]), EXIT_PARTIAL)
        if artifact["status"] != entry.get("status"):
            fail(f"parity {entry.get('id')} artifact status differs from the "
                 "entry", EXIT_PARTIAL)
    status = parity_status(payload.get("entries", []))
    if payload.get("status") != status:
        fail(f"parity status {payload.get('status')!r} does not match its "
             f"entries ({status})", EXIT_PARTIAL)


def validate_run(payload: dict) -> None:
    _validate_doc(payload, RUN_SCHEMA_PATH, "run", EXIT_PARTIAL)


def validate_gate(payload: dict) -> None:
    _validate_doc(payload, GATE_SCHEMA_PATH, "gate", EXIT_PARTIAL)


def validate_baseline(payload: dict) -> None:
    _validate_doc(payload, BASELINE_SCHEMA_PATH, "baseline", EXIT_PARTIAL)


def _read_validated(path: Path, validate, *, attested: bool = False) -> dict:
    payload = read_json(path)
    validate(payload)
    if attested:
        unattested = attestation_mismatch(payload.get("build", {}),
                                          payload.get("code", {}))
        if unattested is not None:
            fail(f"{path}: {unattested}", EXIT_STALE)
    return payload


def read_parity(path: Path) -> dict:
    return _read_validated(path, validate_parity, attested=True)


def read_run(path: Path) -> dict:
    # The decision points (gate/accept) read artifacts from disk; attesting
    # here covers them once instead of re-checking in every gate branch.
    return _read_validated(path, validate_run, attested=True)


def read_baseline(path: Path) -> dict:
    return _read_validated(path, validate_baseline)


def manifest_for(args, suite, tier_sha, file_sha, parity_sha, model, model_sha,
                 build, hardware, code, run_id, purpose, case_ids,
                 gpu_preflight) -> dict:
    seed = None
    measurement = {"kind": suite["measurement"]["kind"], "reps": args.reps,
                   "warmup": suite["measurement"]["warmup"],
                   "prefill_chunk": args.prefill_chunk}
    config_sha = sha256_bytes(canonical_json({
        "backend": args.backend, "measurement": measurement, "build": build,
    }))
    return {
        "schema_version": MANIFEST_SCHEMA,
        "run_id": run_id,
        "created_at": utc_now(),
        "producer": {"name": BENCH_PRODUCER, "version": BENCH_VERSION},
        "code": code,
        "suite": {"id": suite["id"], "version": suite["version"],
                  "tier": args.tier, "sha256": tier_sha, "file_sha256": file_sha,
                  "parity_sha256": parity_sha},
        "model": {"path": str(model), "sha256": model_sha,
                  "bytes": model.stat().st_size},
        "backend": args.backend,
        "measurement": measurement,
        "seed": seed,
        "config_sha256": config_sha,
        "kernel_tier": "A",
        "adapter": None,
        "purpose": purpose,
        "case_ids": case_ids,
        "gpu_preflight": {"status": gpu_preflight["status"]},
        "build": build,
        "hardware": hardware,
        "artifacts": {"run_json": "run.json"},
    }


def _measure_rep(args, case: dict, tokens: list[int], prompt_file: Path,
                 run_dir: Path, rep: int, nvml: NvmlMemory | None) -> tuple[dict | None, str | None]:
    case_id = case["id"]
    case_json = run_dir / "logs" / f"{case_id}-rep{rep}.json"
    stdout_path = run_dir / "logs" / f"{case_id}-rep{rep}.stdout.log"
    stderr_path = run_dir / "logs" / f"{case_id}-rep{rep}.stderr.log"
    command = [
        str(args.cli), "--backend", args.backend, "--model", str(args.model),
        "--tokens-file", str(prompt_file), "--benchmark",
        str(case["decode_steps"]), "--prefill-chunk", str(args.prefill_chunk),
        "--benchmark-json", str(case_json),
    ]
    start = time.monotonic()
    peak = None
    max_rss_kb = None
    peak_temperature = None
    peak_sm_clock = None
    peak_throttle = None
    last_rss = 0.0
    last_telemetry = 0.0
    if not args.allow_busy_gpu and nvml is not None:
        busy = nvml.processes()
        if busy is None:
            return None, f"{case_id} rep {rep} NVML process query failed"
        if busy:
            return None, f"{case_id} rep {rep} GPU became busy"
    child_env = os.environ.copy()
    # nvidia-smi enumerates by PCI bus; force CUDA to do the same so the
    # recorded GPU index, NVML telemetry, and the engine target one device.
    child_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    try:
        with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
            process = subprocess.Popen(
                command, stdout=stdout, stderr=stderr, start_new_session=True,
                env=child_env)
            while process.poll() is None:
                elapsed = time.monotonic() - start
                if elapsed > args.timeout_s:
                    try:
                        os.killpg(os.getpgid(process.pid), 9)
                    except OSError:
                        pass
                    process.wait()
                    return None, f"{case_id} rep {rep} timed out"
                if nvml is not None:
                    sample = nvml.used_bytes(process.pid)
                    if sample is not None:
                        peak = sample if peak is None else max(peak, sample)
                if elapsed - last_rss >= 1.0:
                    rss = process_rss_kb(process.pid)
                    if rss is not None:
                        max_rss_kb = rss if max_rss_kb is None else max(max_rss_kb, rss)
                    last_rss = elapsed
                if nvml is not None and elapsed - last_telemetry >= 0.5:
                    telemetry = nvml.telemetry()
                    temperature = telemetry.get("temperature_c")
                    clock = telemetry.get("sm_clock_mhz")
                    if temperature is not None:
                        peak_temperature = (temperature if peak_temperature is None
                                            else max(peak_temperature, temperature))
                    if clock is not None:
                        peak_sm_clock = (clock if peak_sm_clock is None
                                         else max(peak_sm_clock, clock))
                    throttle = telemetry.get("throttle")
                    if throttle is not None:
                        peak_throttle = (throttle if peak_throttle is None
                                         else peak_throttle | throttle)
                    last_telemetry = elapsed
                time.sleep(0.1)
            returncode = process.wait()
    except OSError as error:
        return None, f"{case_id} rep {rep} spawn failed: {error}"
    wall_s = time.monotonic() - start
    if returncode != 0:
        return None, f"{case_id} rep {rep} exited {returncode}: {log_tail(stderr_path)}"
    try:
        payload = read_json(case_json)
        validate_benchmark(payload)
    except BenchError as error:
        return None, f"{case_id} rep {rep} {error}"
    if payload.get("schema") != BENCH_SCHEMA:
        return None, f"{case_id} rep {rep} benchmark schema mismatch"
    required = ("prompt_tokens", "prefill_tokens_per_s", "prefill_s",
                "decode_s", "decode_steps", "decode_tokens_per_s")
    if any(key not in payload for key in required):
        return None, f"{case_id} rep {rep} benchmark JSON is incomplete"
    if payload["prompt_tokens"] != len(tokens):
        return None, f"{case_id} rep {rep} prompt token count mismatch"
    prefill_s = float(payload["prefill_s"])
    decode_s = float(payload["decode_s"])
    prefill_tokens_per_s = float(payload["prefill_tokens_per_s"])
    decode_tokens_per_s = float(payload["decode_tokens_per_s"])
    decode_steps = int(payload["decode_steps"])
    if (not math.isfinite(prefill_s) or not math.isfinite(decode_s) or
            prefill_s <= 0.0 or decode_s <= 0.0 or
            not math.isfinite(prefill_tokens_per_s) or
            not math.isfinite(decode_tokens_per_s) or
            prefill_tokens_per_s <= 0.0 or decode_tokens_per_s <= 0.0):
        return None, f"{case_id} rep {rep} benchmark timing is not positive/finite"
    if decode_steps != case["decode_steps"]:
        return None, f"{case_id} rep {rep} decode step count mismatch"
    if int(payload["prefill_chunk"]) != args.prefill_chunk:
        return None, f"{case_id} rep {rep} prefill chunk mismatch"
    if payload["speculative"]:
        return None, f"{case_id} rep {rep} speculative benchmark is unsupported"
    if not math.isfinite(wall_s):
        return None, f"{case_id} rep {rep} wall time is not finite"
    return {
        "rep": rep,
        "prefill_s": prefill_s,
        "decode_s": decode_s,
        "decode_steps": decode_steps,
        "prefill_tokens_per_s": prefill_tokens_per_s,
        "decode_tokens_per_s": decode_tokens_per_s,
        "peak_device_bytes": peak,
        "max_rss_kb": max_rss_kb,
        "wall_s": wall_s,
        "gpu_temperature_c": peak_temperature,
        "gpu_sm_clock_mhz": peak_sm_clock,
        "gpu_throttle": (f"0x{peak_throttle:016x}"
                         if peak_throttle is not None else None),
    }, None


def measure_case(args, case: dict, tokens: list[int], prompt_payload: bytes,
                 prompt_file: Path, run_dir: Path,
                 nvml: NvmlMemory | None) -> dict:
    samples = []
    error = None
    for rep in range(args.reps):
        sample, rep_error = _measure_rep(args, case, tokens, prompt_file, run_dir,
                                         rep, nvml)
        if rep_error is not None:
            error = rep_error
            break
        samples.append(sample)
    stats = {metric: median_mad([sample.get(metric) for sample in samples])
             for metric in METRICS}
    return {
        "case_id": case["id"],
        "prompt_tokens": len(tokens),
        "prompt_sha256": sha256_bytes(prompt_payload),
        "decode_steps": case["decode_steps"],
        "gate": bool(case["gate"]),
        "promote": bool(case["promote"]),
        "samples": samples,
        "stats": stats,
        "error": error,
    }


def _execute_run(args, suite: dict, tier: str, out_root: Path,
                 case_ids: list[str] | None = None,
                 provenance: dict | None = None,
                 purpose: str = "measure") -> tuple[dict, Path]:
    all_cases = effective_cases(suite, tier)
    selected = set(case_ids) if case_ids is not None else None
    cases = ([case for case in all_cases if case["id"] in selected]
             if selected is not None else all_cases)
    if not cases:
        fail("no cases selected")
    if purpose not in ("measure", "confirm"):
        fail(f"unknown run purpose: {purpose}")
    expected_ids = [case["id"] for case in all_cases]
    selected_ids = [case["id"] for case in cases]
    hardware = (hardware_info() if provenance is None
                else provenance["hardware"])
    nvml = NvmlMemory([gpu["index"] for gpu in hardware["gpus"]])
    if args.allow_busy_gpu:
        gpu_preflight = {"status": "bypassed", "processes": []}
    else:
        busy = nvml.processes()
        if busy is None:
            fail("NVML cannot enumerate compute processes; refusing to measure "
                 "(pass --allow-busy-gpu to override)", EXIT_SKIP)
        if busy:
            detail = ", ".join(
                f"gpu {item['gpu_index']} pid {item['pid']} "
                f"({item['used_bytes'] / MIB:.0f} MiB)"
                if item["used_bytes"] is not None
                else f"gpu {item['gpu_index']} pid {item['pid']} (unknown MiB)"
                for item in busy)
            fail(f"GPU is busy with another process: {detail}", EXIT_NOISY)
        gpu_preflight = {"status": "clear", "processes": []}
    if provenance is None:
        code = git_info()
        build = build_info(args.cli, args.build_dir)
        # Refuse before hashing/loading the model: a build tree that was not
        # rebuilt after this commit would measure an older binary under HEAD's
        # name.
        unattested = attestation_mismatch(build, code)
        if unattested is not None:
            fail(f"cannot measure this commit: {unattested}; rebuild the "
                 "engine build tree", EXIT_STALE)
        tier_sha = tier_digest(suite, tier)
        file_sha = sha256_file(args.suite)
        model_sha = model_sha256(args.model)
    else:
        code = provenance["code"]
        tier_sha = provenance["tier_sha"]
        file_sha = provenance["file_sha"]
        model_sha = provenance["model_sha"]
        build = provenance["build"]
    run_id = make_run_id(code["commit"])
    run_dir = out_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "logs").mkdir()
    (run_dir / "tokens").mkdir()
    parity_sha = parity_digest(suite)
    manifest = manifest_for(args, suite, tier_sha, file_sha, parity_sha, args.model,
                            model_sha, build, hardware, code, run_id, purpose,
                            selected_ids, gpu_preflight)
    validate_manifest(manifest)
    manifest_path = run_dir / "manifest.json"
    manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    manifest_path.write_text(manifest_text, encoding="utf-8")
    manifest_sha = sha256_bytes(manifest_text.encode("utf-8"))

    measured = {}
    for case in cases:
        tokens = prompt_tokens(case["prompt"])
        payload = prompt_bytes(tokens)
        prompt_file = run_dir / "tokens" / f"{case['id']}.i32"
        prompt_file.write_bytes(payload)
        measured[case["id"]] = measure_case(args, case, tokens, payload, prompt_file,
                                            run_dir, nvml)
    status = "ok" if all(case["error"] is None for case in measured.values()) else "failed"
    run = {
        "schema": RUN_SCHEMA,
        "run_id": run_id,
        "created_at": manifest["created_at"],
        "manifest_sha256": manifest_sha,
        "producer": manifest["producer"],
        "suite": {"id": suite["id"], "version": suite["version"], "tier": tier,
                  "sha256": tier_sha, "file_sha256": file_sha,
                  "parity_sha256": parity_sha},
        "code": code,
        "model": manifest["model"],
        "backend": args.backend,
        "measurement": manifest["measurement"],
        "build": build,
        "hardware": hardware,
        "purpose": purpose,
        "case_ids": selected_ids,
        "gpu_preflight": gpu_preflight,
        "cases_expected": expected_ids,
        "cases": measured,
        "status": status,
        "errors": [case["error"] for case in measured.values() if case["error"]],
    }
    run_path = run_dir / "run.json"
    validate_run(run)
    write_json(run_path, run)
    print(f"run: {run_path}")
    print(f"manifest: {manifest_path}")
    return run, run_path


def _environment_identity(record: dict) -> dict:
    model_sha = record.get("model", {}).get("sha256")
    if model_sha is None:
        model_sha = record.get("model_sha256")
    return {
        "producer_version": record.get("producer", {}).get("version"),
        "suite_id": record.get("suite", {}).get("id"),
        "suite_version": record.get("suite", {}).get("version"),
        "model_sha256": model_sha,
        "backend": record.get("backend"),
        "measurement": {key: record.get("measurement", {}).get(key)
                        for key in ("kind", "warmup", "prefill_chunk")},
        "build": {key: record.get("build", {}).get(key)
                  for key in ("cmake_build_type", "cuda_arch")},
        "gpu": {key: (record.get("hardware", {}).get("gpus") or [{}])[0].get(key)
                for key in ("name", "uuid", "driver")},
    }


def _identity_mismatch(first: dict, second: dict) -> str | None:
    first_env = _environment_identity(first)
    second_env = _environment_identity(second)
    for key, value in first_env.items():
        if value is None or second_env[key] is None:
            return f"{key} missing"
        if isinstance(value, dict) and (
                any(item is None for item in value.values()) or
                any(item is None for item in second_env[key].values())):
            return f"{key} missing"
        if value != second_env[key]:
            return f"{key} mismatch"
    return None


def _environment_mismatch(run: dict, baseline: dict) -> str | None:
    return _identity_mismatch(run, baseline)


def _tier_mismatch(run: dict, baseline: dict) -> str | None:
    mismatch = _environment_mismatch(run, baseline)
    if mismatch is not None:
        return mismatch
    tier = run.get("suite", {}).get("tier")
    if tier not in baseline.get("tiers", {}):
        return f"baseline has no tier {tier}"
    if run["suite"].get("sha256") != baseline["tiers"][tier].get("sha256"):
        return "suite tier digest mismatch"
    return None


def _metric_verdict(base: dict, run: dict, metric: str) -> dict:
    spec = METRICS[metric]
    base_median = base.get("median")
    run_median = run.get("median")
    if base_median is None or run_median is None:
        return {"metric": metric, "status": "missing",
                "base": base_median, "run": run_median}
    sigma = base.get("mad") or 0.0
    margin = max(Z_SCORE * sigma, spec["rel_floor"] * abs(base_median),
                 spec["abs_floor"])
    delta = run_median - base_median
    signed = (delta if spec["higher_is_better"] else -delta)
    status = ("regressed" if signed < -margin else
              "progress" if signed > margin else "flat")
    return {"metric": metric, "status": status, "base": base_median,
            "run": run_median, "delta": delta, "margin": margin}


def _score(tier_base: dict, run: dict) -> float | None:
    promote = [case_id for case_id, case in tier_base["cases"].items()
               if case.get("promote") and case.get("gate", True)]
    use = promote if promote else [
        case_id for case_id, case in tier_base["cases"].items()
        if case.get("gate", True)]
    ratios = []
    for case_id in use:
        base_case = tier_base["cases"].get(case_id)
        run_case = run["cases"].get(case_id)
        if not base_case or not run_case:
            return None
        for metric, spec in METRICS.items():
            if not spec["scored"]:
                continue
            base_median = base_case["metrics"].get(metric, {}).get("median")
            run_median = run_case["stats"].get(metric, {}).get("median")
            if base_median is None or run_median is None:
                return None
            ratios.append(math.log(run_median / base_median))
    return math.exp(sum(ratios) / len(ratios)) if ratios else None


def evaluate_gate(run: dict, baseline: dict, *, allow_dirty: bool = False,
                  confirm: dict | None = None,
                  parity: dict | None = None) -> tuple[dict, int]:
    checks: list[dict] = []

    def stop(status: str, code: int, reason: str | None = None,
             **summary) -> tuple[dict, int]:
        gate = {"schema": GATE_SCHEMA, "status": status, "checks": checks}
        if reason is not None:
            gate["reason"] = reason
        gate.update(summary)
        return gate, code

    if run.get("status") != "ok":
        return stop("partial", EXIT_PARTIAL, "run status is not ok")
    if run.get("purpose", "measure") != "measure":
        return stop("stale", EXIT_STALE, "run purpose is not measure")
    if run.get("gpu_preflight", {}).get("status", "clear") != "clear":
        return stop("noisy", EXIT_NOISY, "GPU preflight is not clear")
    if parity is not None:
        if parity.get("model_sha256") != baseline.get("model_sha256"):
            return stop("stale", EXIT_STALE, "parity model mismatch")
        parity_code = parity.get("code", {})
        run_code = run.get("code", {})
        if parity_code.get("commit") != run_code.get("commit"):
            return stop("stale", EXIT_STALE, "parity commit mismatch")
        if parity_code.get("dirty") and not run_code.get("dirty"):
            return stop("stale", EXIT_STALE, "parity came from a dirty tree")
        if parity.get("backend") != run.get("backend"):
            return stop("stale", EXIT_STALE, "parity backend mismatch")
        if parity.get("build", {}).get("cli_sha256") != run.get("build", {}).get(
                "cli_sha256"):
            return stop("stale", EXIT_STALE, "parity build mismatch")
        if parity.get("suite", {}).get("parity_sha256") != run["suite"].get(
                "parity_sha256"):
            return stop("stale", EXIT_STALE, "parity suite digest mismatch")
    mismatch = _tier_mismatch(run, baseline)
    if mismatch is not None:
        return stop("stale", EXIT_STALE, mismatch)
    if run.get("code", {}).get("dirty") and not allow_dirty:
        return stop("dirty", EXIT_STALE, "dirty working tree")
    tier = run["suite"]["tier"]
    tier_base = baseline["tiers"][tier]
    reps_min = tier_base.get("reps_min", 1)
    for case_id, case in run["cases"].items():
        if len(case.get("samples", [])) < reps_min:
            return stop("partial", EXIT_PARTIAL,
                        f"{case_id} has fewer than {reps_min} samples")
    temperatures = [sample.get("gpu_temperature_c")
                    for case in run["cases"].values()
                    for sample in case.get("samples", [])
                    if sample.get("gpu_temperature_c") is not None]
    if temperatures and max(temperatures) > MAX_GPU_TEMPERATURE_C:
        return stop("noisy", EXIT_NOISY,
                    f"GPU temperature {max(temperatures):.1f} C")
    if parity is not None and parity.get("status") != "ok":
        checks.append({"check": "parity", "status": "failed"})
        return stop("parity-failed", EXIT_REGRESSION, score=_score(tier_base, run),
                    promotable=False, regressions=[],
                    missing_required=[], parity="failed")
    regressions = []
    missing_required = []
    for case_id, base_case in tier_base["cases"].items():
        case = run["cases"].get(case_id)
        if case is None:
            return stop("partial", EXIT_PARTIAL, f"missing case {case_id}")
        if case.get("prompt_sha256") != base_case.get("prompt_sha256"):
            return stop("stale", EXIT_STALE,
                        f"prompt hash mismatch for {case_id}")
        if not base_case.get("gate", True):
            continue
        for metric, spec in METRICS.items():
            if not spec["gate"]:
                continue
            base_stats = base_case.get("metrics", {}).get(metric)
            run_stats = case.get("stats", {}).get(metric)
            if not base_stats or base_stats.get("median") is None:
                if spec["required_for_promotion"]:
                    missing_required.append(f"{case_id}/{metric}")
                continue
            if not run_stats or run_stats.get("median") is None:
                checks.append({"case": case_id, "metric": metric,
                               "status": "missing"})
                if spec["required_for_promotion"]:
                    missing_required.append(f"{case_id}/{metric}")
                continue
            verdict = _metric_verdict(base_stats, run_stats, metric)
            verdict["case"] = case_id
            checks.append(verdict)
            if verdict["status"] == "regressed":
                regressions.append(f"{case_id}/{metric}")
    score = _score(tier_base, run)
    promotable = False
    if parity is None:
        parity_state = "missing"
    else:
        checks.append({"check": "parity", "status": "ok"})
        parity_state = "ok"
        promotable = bool(
            tier_base.get("promotion", False) and not regressions and
            not missing_required and score is not None and
            score >= tier_base.get("min_score", PROMOTE_MIN_SCORE))
    summary = {"score": score, "promotable": promotable,
               "regressions": regressions,
               "missing_required": sorted(missing_required),
               "parity": parity_state}
    if not regressions:
        return stop("pass", EXIT_OK, **summary)
    if confirm is None:
        return stop("needs-confirm", EXIT_REGRESSION, **summary)
    if confirm.get("schema") != RUN_SCHEMA:
        return stop("stale-confirm", EXIT_STALE, "confirm schema mismatch",
                    **summary)
    if confirm.get("purpose") not in ("measure", "confirm"):
        return stop("stale-confirm", EXIT_STALE,
                    "confirm purpose is invalid", **summary)
    if confirm.get("run_id") == run.get("run_id"):
        return stop("stale-confirm", EXIT_STALE,
                    "run and confirm are the same run", **summary)
    if confirm.get("status") != "ok":
        return stop("partial-confirm", EXIT_PARTIAL,
                    "confirm run status is not ok", **summary)
    if confirm.get("code", {}).get("commit") != run.get("code", {}).get("commit"):
        return stop("stale-confirm", EXIT_STALE, "confirm commit mismatch",
                    **summary)
    if (bool(confirm.get("code", {}).get("dirty")) !=
            bool(run.get("code", {}).get("dirty")) or
            confirm.get("code", {}).get("diff_sha256") !=
            run.get("code", {}).get("diff_sha256")):
        return stop("stale-confirm", EXIT_STALE, "confirm tree mismatch",
                    **summary)
    if confirm.get("build", {}).get("cli_sha256") != run.get("build", {}).get(
            "cli_sha256"):
        return stop("stale-confirm", EXIT_STALE, "confirm build mismatch",
                    **summary)
    confirm_mismatch = _environment_mismatch(confirm, baseline)
    if confirm_mismatch is None and confirm.get("suite", {}).get(
            "sha256") != run["suite"].get("sha256"):
        confirm_mismatch = "confirm suite tier digest mismatch"
    if confirm_mismatch is not None:
        return stop("stale-confirm", EXIT_STALE, confirm_mismatch, **summary)
    confirmed = []
    for check in checks:
        if check.get("status") != "regressed":
            continue
        confirm_case = confirm["cases"].get(check["case"])
        if confirm_case is None:
            return stop("partial-confirm", EXIT_PARTIAL,
                        f"confirm run is missing {check['case']}", **summary)
        if (confirm_case.get("prompt_sha256") !=
                tier_base["cases"][check["case"]].get("prompt_sha256")):
            return stop("stale-confirm", EXIT_STALE,
                        f"confirm prompt mismatch for {check['case']}", **summary)
        base_stats = tier_base["cases"][check["case"]]["metrics"][check["metric"]]
        confirm_stats = confirm_case.get("stats", {}).get(check["metric"])
        if not confirm_stats or confirm_stats.get("median") is None:
            return stop("partial-confirm", EXIT_PARTIAL,
                        f"confirm is missing {check['case']}/{check['metric']}",
                        **summary)
        verdict = _metric_verdict(base_stats, confirm_stats, check["metric"])
        if verdict["status"] == "regressed":
            confirmed.append(f"{check['case']}/{check['metric']}")
    summary["confirm_regressions"] = sorted(confirmed)
    if confirmed:
        return stop("regressed", EXIT_REGRESSION, **summary)
    return stop("unstable", EXIT_OK, **summary)


def print_gate(gate: dict) -> None:
    def fmt(value):
        return "n/a" if value is None else f"{value:.6g}"

    print(f"gate: {gate.get('status')} score={gate.get('score')} "
          f"promotable={gate.get('promotable')} parity={gate.get('parity')}")
    if gate.get("missing_required"):
        print(f"  missing required: {', '.join(gate['missing_required'])}")
    for check in gate.get("checks", []):
        if "case" not in check:
            print(f"  {check.get('check')}: {check.get('status')}")
            continue
        print(f"  {check['case']:12s} {check['metric']:24s} "
              f"base={fmt(check.get('base')):>12s} run={fmt(check.get('run')):>12s} "
              f"delta={(check.get('delta') or 0):+9.3g} "
              f"margin={fmt(check.get('margin')):>10s} {check['status']}")


def _load_baseline(path: Path) -> dict:
    if not path.is_file():
        fail(f"baseline not found: {path}", EXIT_STALE)
    return read_baseline(path)


def _finish_gate(gate: dict, code: int, *, run_id: str, baseline_id,
                 out_path: Path | None, parity_path: Path | None = None) -> int:
    gate["run_id"] = run_id
    gate["baseline_id"] = baseline_id
    if parity_path is not None and gate.get("parity") in ("ok", "failed"):
        gate["parity_artifact_sha256"] = sha256_file(parity_path)
    if out_path is not None:
        validate_gate(gate)
        write_json(out_path, gate)
        print(f"gate: {out_path}")
    print_gate(gate)
    print(f"verdict: {gate['status'].upper()} (exit {code})")
    return code


def _verify_manifest(run_path: Path, run: dict) -> None:
    manifest_path = run_path.parent / "manifest.json"
    if not manifest_path.is_file():
        fail(f"manifest not found next to {run_path}", EXIT_STALE)
    if sha256_file(manifest_path) != run.get("manifest_sha256"):
        fail("manifest hash does not match run.json", EXIT_STALE)
    manifest = read_json(manifest_path)
    validate_manifest(manifest)
    for field in ("run_id", "created_at", "producer", "code", "suite", "model",
                  "backend", "measurement", "purpose", "case_ids", "build",
                  "hardware"):
        if manifest.get(field) != run.get(field):
            fail(f"manifest/run mismatch for {field}", EXIT_STALE)
    if (manifest.get("gpu_preflight", {}).get("status") !=
            run.get("gpu_preflight", {}).get("status")):
        fail("manifest/run mismatch for gpu_preflight", EXIT_STALE)


def validate_handoff(payload: dict) -> None:
    _validate_doc(payload, HANDOFF_SCHEMA_PATH, "handoff", EXIT_PARTIAL)


def _write_handoff(args, run: dict, run_path: Path,
                   gate: dict | None) -> None:
    """Tell an orchestrator where this run's artifacts are, whatever the exit.

    `run` writes artifacts into a directory whose name it picks, so callers that
    must feed the gate and the store need this pointer instead of globbing the
    results tree (and racing with runs they did not start).
    """
    if args.handoff_out is None:
        return
    # Only what a caller cannot derive: the directory run picked, whether a
    # gate was written, and its status. Verdict details live in gate.json.
    payload = {
        "schema": HANDOFF_SCHEMA,
        "run_id": run["run_id"],
        "run_path": str(run_path),
        "gate_path": (str(run_path.parent / "gate.json")
                      if gate is not None else None),
        "gate_status": gate.get("status") if gate else None,
    }
    validate_handoff(payload)
    write_json(args.handoff_out, payload)
    print(f"handoff: {args.handoff_out}")


def command_run(args) -> int:
    suite = load_suite(args.suite)
    # Fail before measuring if the contract schema itself is unusable.
    _schema(RUN_SCHEMA_PATH)
    tier = suite["tiers"].get(args.tier)
    if tier is None:
        fail(f"unknown tier: {args.tier}")
    if args.reps is None:
        args.reps = tier["reps"]
    if args.reps <= 0:
        fail("--reps must be positive")
    if args.backend != suite["measurement"]["backend"]:
        fail("backend does not match the suite measurement")
    if args.prefill_chunk is None:
        args.prefill_chunk = suite["measurement"]["prefill_chunk"]
    if args.prefill_chunk <= 0:
        fail("--prefill-chunk must be positive")
    args.model = Path(args.model)
    args.cli = Path(args.cli)
    if not args.model.is_file():
        fail(f"model not found: {args.model}", EXIT_SKIP)
    if not args.cli.is_file():
        fail(f"CLI not found: {args.cli}", EXIT_SKIP)
    # Parse a supplied parity artifact before the expensive measurement so a
    # missing or malformed file fails before the run.
    parity = read_parity(Path(args.parity)) if args.parity else None
    args.out.mkdir(parents=True, exist_ok=True)
    run, run_path = _execute_run(args, suite, args.tier, args.out)
    if run["status"] != "ok":
        _write_handoff(args, run, run_path, None)
        return EXIT_PARTIAL
    if args.baseline is None:
        _write_handoff(args, run, run_path, None)
        return EXIT_OK
    baseline = _load_baseline(Path(args.baseline))
    gate, code = evaluate_gate(run, baseline, allow_dirty=args.allow_dirty,
                               parity=parity)
    if gate["status"] == "needs-confirm" and args.confirm:
        regressed = sorted({item.split("/", 1)[0] for item in gate["regressions"]})
        provenance = {
            "code": run["code"], "tier_sha": run["suite"]["sha256"],
            "file_sha": run["suite"]["file_sha256"],
            "model_sha": run["model"]["sha256"], "hardware": run["hardware"],
            "build": run["build"],
        }
        confirm, _ = _execute_run(args, suite, args.tier, args.out, regressed,
                                  provenance, purpose="confirm")
        if confirm["status"] != "ok":
            _write_handoff(args, run, run_path, None)
            return EXIT_PARTIAL
        gate, code = evaluate_gate(run, baseline, allow_dirty=args.allow_dirty,
                                   confirm=confirm, parity=parity)
        gate["confirm_run"] = confirm["run_id"]
    result = _finish_gate(
        gate, code, run_id=run["run_id"],
        baseline_id=baseline.get("baseline_id"),
        out_path=run_path.parent / "gate.json",
        parity_path=Path(args.parity) if args.parity else None)
    _write_handoff(args, run, run_path, gate)
    return result


def command_gate(args) -> int:
    run_path = Path(args.run)
    _schema(GATE_SCHEMA_PATH)
    run = read_run(run_path)
    baseline = _load_baseline(Path(args.baseline))
    _verify_manifest(run_path, run)
    confirm = read_run(Path(args.confirm_run)) if args.confirm_run else None
    if args.confirm_run:
        _verify_manifest(Path(args.confirm_run), confirm)
    parity = read_parity(Path(args.parity)) if args.parity else None
    gate, code = evaluate_gate(run, baseline, allow_dirty=args.allow_dirty,
                               confirm=confirm, parity=parity)
    return _finish_gate(
        gate, code, run_id=run.get("run_id"),
        baseline_id=baseline.get("baseline_id"),
        out_path=Path(args.out) if args.out else None,
        parity_path=Path(args.parity) if args.parity else None)


def _accept_identity(first: dict, second: dict) -> str | None:
    mismatch = _identity_mismatch(first, second)
    if mismatch is not None:
        return mismatch
    if first["suite"].get("tier") != second["suite"].get("tier"):
        return "suite tier mismatch"
    if first["suite"].get("sha256") != second["suite"].get("sha256"):
        return "suite tier digest mismatch"
    if first["code"].get("commit") != second["code"].get("commit"):
        return "commit mismatch"
    return None


def _merge_tier_baseline(first_run: dict, second_run: dict, tolerance: float,
                         promotion: bool = False,
                         min_score: float = PROMOTE_MIN_SCORE) -> dict:
    runs = [first_run, second_run]
    cases = {}
    first_run = runs[0]
    for case_id, first_case in first_run["cases"].items():
        second_case = runs[1]["cases"].get(case_id)
        if second_case is None:
            fail(f"second run is missing case {case_id}", EXIT_STALE)
        metrics = {}
        for metric in METRICS:
            first_stats = first_case["stats"].get(metric)
            second_stats = second_case["stats"].get(metric)
            first_median = first_stats.get("median") if first_stats else None
            second_median = second_stats.get("median") if second_stats else None
            if (METRICS[metric]["gate"] and first_median is not None and
                    second_median is not None):
                reference = max(abs(first_median), abs(second_median), 1.0)
                if abs(first_median - second_median) / reference > tolerance:
                    fail(f"{case_id}/{metric} differs by more than "
                         f"{tolerance:.1%} between the two accept runs",
                         EXIT_NOISY)
            values = []
            for run in runs:
                values.extend(sample.get(metric)
                              for sample in run["cases"][case_id]["samples"]
                              if sample.get(metric) is not None)
            metrics[metric] = median_mad(values)
        cases[case_id] = {
            "prompt_tokens": first_case["prompt_tokens"],
            "prompt_sha256": first_case["prompt_sha256"],
            "decode_steps": first_case["decode_steps"],
            "gate": first_case.get("gate", True),
            "promote": first_case["promote"],
            "metrics": metrics,
        }
    return {
        "sha256": first_run["suite"]["sha256"],
        "promotion": promotion,
        "min_score": min_score,
        "reps_min": min(len(run["cases"][case_id]["samples"])
                        for run in runs for case_id in run["cases"]),
        "accepted_runs": [run["run_id"] for run in runs],
        "accepted_manifests": [run.get("manifest_sha256") for run in runs],
        "source_commit": first_run["code"]["commit"],
        "cases": cases,
    }


def command_accept(args) -> int:
    paths = [Path(path) for path in args.run]
    if len(paths) != 2:
        fail("accept requires exactly two --run arguments")
    runs = [read_run(path) for path in paths]
    if not 0.0 < args.tolerance <= 1.0:
        fail("--tolerance must be in (0, 1]")
    for path, run in zip(paths, runs):
        _verify_manifest(path, run)
    first, second = runs
    if first.get("run_id") == second.get("run_id"):
        fail("accept requires two independent runs, not the same run twice",
             EXIT_STALE)
    mismatch = _accept_identity(first, second)
    if mismatch:
        fail(f"runs are not comparable: {mismatch}", EXIT_STALE)
    suite = load_suite(args.suite)
    tier = first["suite"]["tier"]
    if (first["suite"].get("id"), first["suite"].get("version")) != (
            suite["id"], suite["version"]):
        fail("run suite does not match --suite", EXIT_STALE)
    expected_cases = {case["id"]: case for case in effective_cases(suite, tier)}
    expected = set(expected_cases)
    expected_digest = tier_digest(suite, tier)
    for run in runs:
        if run.get("status") != "ok":
            fail("accept refuses a failed run", EXIT_PARTIAL)
        if run.get("purpose", "measure") != "measure":
            fail("accept refuses a confirm/subset run", EXIT_STALE)
        if run.get("gpu_preflight", {}).get("status") != "clear":
            fail("accept refuses a run without a clear GPU preflight", EXIT_STALE)
        if run.get("code", {}).get("dirty"):
            fail("accept refuses a dirty run", EXIT_STALE)
        if set(run.get("cases", {})) != expected:
            fail(f"run {run.get('run_id')} does not cover every {tier} case",
                 EXIT_STALE)
        if run.get("suite", {}).get("sha256") != expected_digest:
            fail(f"run {run.get('run_id')} does not match the current suite",
                 EXIT_STALE)
        for case_id, case in expected_cases.items():
            if not case["gate"]:
                continue
            for metric, spec in METRICS.items():
                if not spec["required_for_promotion"]:
                    continue
                if run["cases"][case_id]["stats"][metric]["median"] is None:
                    fail(f"run {run.get('run_id')} is missing {case_id}/{metric}",
                         EXIT_PARTIAL)
    tier_base = _merge_tier_baseline(
        first, second, args.tolerance, suite["tiers"][tier]["promotion"],
        suite["promotion"]["min_score"])
    baseline_path = Path(args.out)
    if baseline_path.is_file():
        baseline = read_baseline(baseline_path)
        mismatch = _environment_mismatch(first, baseline)
        if mismatch:
            fail(f"existing baseline mismatch: {mismatch}", EXIT_STALE)
    else:
        baseline = {
            "schema": BASELINE_SCHEMA,
            "baseline_id": args.baseline_id,
            "created_at": utc_now(),
            "producer": {"name": BENCH_PRODUCER, "version": BENCH_VERSION},
            "suite": {"id": first["suite"]["id"],
                      "version": first["suite"]["version"]},
            "model_sha256": first["model"]["sha256"],
            "backend": first["backend"],
            "measurement": first["measurement"],
            "build": first["build"],
            "hardware": first["hardware"],
            "tiers": {},
        }
    baseline["tiers"][tier] = tier_base
    baseline["updated_at"] = utc_now()
    validate_baseline(baseline)
    write_json(baseline_path, baseline)
    print(f"baseline: {baseline_path} tier={tier}")
    for case_id, case in tier_base["cases"].items():
        print(f"  {case_id}: {case['metrics']['decode_tokens_per_s']['median']:.3f} decode t/s")
    return EXIT_OK


def _case_order(case_id: str) -> tuple:
    """Sort ctx buckets numerically, with unknown ids last and stable."""
    prefix, _, size = case_id.partition("-")
    try:
        return (0, int(size), prefix)
    except ValueError:
        return (1, 0, case_id)


def _gate_for_run(run_path: Path, run_id: str) -> dict | None:
    """The gate verdict stored beside a run, when it names that same run.

    `gate.json` is optional (a run without --baseline has none) and this
    diagnostic export reads it leniently: a missing or malformed verdict
    blanks the CSV's gate columns instead of failing the whole report.
    """
    if not run_id:
        return None
    path = run_path.with_name("gate.json")
    if not path.is_file():
        return None
    try:
        gate = read_json(path)
    except BenchError:
        return None
    if not isinstance(gate, dict) or gate.get("run_id") != run_id:
        return None
    return gate


def _load_reference(path: Path, schema_path: Path, label: str) -> dict:
    data = read_json(path)
    _validate_doc(data, schema_path, label, EXIT_PARTIAL)
    return data


def load_llama_reference(path: Path) -> dict:
    """The pinned llama.cpp reference numbers used by the README table."""
    return _load_reference(path, LLAMA_REFERENCE_SCHEMA_PATH, "llama reference")


def readout_row(rows: list[tuple], baseline: dict | None = None,
                run_id: str | None = None) -> dict:
    """The clean, publishable standard run the README table should show.

    A candidate is clean (not dirty, status ok), standard tier, covers all four
    table cases, and has a passing parity gate. When `baseline` is supplied,
    the gate and the run's tier digest must also match that committed baseline.
    An explicit run id only narrows this eligible set; it cannot publish a run
    the gate did not pass.
    """
    candidates = []
    tier_base = (baseline or {}).get("tiers", {}).get("standard", {})
    for _, run, _, gate in rows:
        if run.get("suite", {}).get("tier") != "standard":
            continue
        code = run.get("code", {})
        if code.get("dirty") or run.get("status") != "ok":
            continue
        if not all(case_id in run.get("cases", {})
                   for case_id, _ in README_CASES):
            continue
        gate = gate or {}
        if gate.get("status") != "pass" or gate.get("parity") != "ok":
            continue
        if baseline is not None and (
                gate.get("baseline_id") != baseline.get("baseline_id")
                or run["suite"].get("sha256") != tier_base.get("sha256")):
            continue
        candidates.append(run)
    if run_id is not None:
        candidates = [run for run in candidates
                      if run.get("run_id") == run_id]
        if not candidates:
            fail(f"readout run not found: {run_id}")
    if not candidates:
        fail("no clean gate-pass standard run found for --readme",
             EXIT_SKIP)
    return candidates[-1]


def readout_markdown(run: dict, reference: dict) -> str:
    """The README single-request table for one recorded standard run."""
    commit = (run.get("code", {}).get("commit") or "nogit")[:7]
    created = (run.get("created_at") or "")[:10]
    measured = reference.get("measured_at", "")
    prefill_metric, decode_metric = README_METRICS
    lines = [
        f"Single-request instinct numbers are from `{commit}` ({created},",
        "standard tier, cold-process medians); the llama.cpp reference is the",
        f"pinned `{reference['build']}` build ({measured}).",
        "",
        "| Prompt | Prefill llama.cpp | Prefill instinct | Ratio | Decode "
        "llama.cpp | Decode instinct | Ratio |",
        "|---|---|---|---|---|---|---|",
    ]
    for case_id, label in README_CASES:
        stats = run["cases"][case_id]["stats"]
        prefill = stats[prefill_metric]["median"]
        decode = stats[decode_metric]["median"]
        ref_prefill = reference["prefill_tokens_per_s"][case_id]
        ref_decode = reference["decode_tokens_per_s"][case_id]
        lines.append(
            f"| {label} | {ref_prefill:.1f} t/s | {prefill:.1f} t/s | "
            f"{prefill / ref_prefill:.2f}× | {ref_decode:.1f} t/s | "
            f"{decode:.1f} t/s | {decode / ref_decode:.2f}× |")
    return "\n".join(lines) + "\n"


def load_serving_reference(path: Path) -> dict:
    """The committed batched-serving readout used by the README table."""
    return _load_reference(path, SERVING_REFERENCE_SCHEMA_PATH,
                           "serving readout")


def serving_markdown(reference: dict) -> str:
    """The README batched-serving table."""
    lines = [
        f"Batched-serving numbers are from the `{reference['engine_commit']}` "
        f"readout ({reference['measured_at']}, not re-run since).",
        "",
        "| Concurrency | llama.cpp | instinct | Ratio | per-request wall "
        "(llama / instinct) |",
        "|---|---|---|---|---|",
    ]
    for row in reference["rows"]:
        ratio = (row["instinct_tokens_per_s"] / row["llama_tokens_per_s"])
        lines.append(
            f"| c={row['concurrency']} | "
            f"{row['llama_tokens_per_s']:.1f} tok/s "
            f"({row['llama_requests_per_s']:.2f} req/s) | "
            f"{row['instinct_tokens_per_s']:.1f} tok/s "
            f"({row['instinct_requests_per_s']:.2f} req/s) | {ratio:.2f}× | "
            f"{row['llama_wall_s']:.3f} / {row['instinct_wall_s']:.3f} s |")
    return "\n".join(lines) + "\n"


def _replace_marked_block(text: str, begin_marker: str, end_marker: str,
                          block: str, path: Path) -> str:
    begin = text.find(begin_marker)
    end = text.find(end_marker)
    if begin < 0 or end < begin:
        fail(f"README markers missing or misordered in {path}")
    if (text.find(begin_marker, begin + 1) >= 0
            or text.find(end_marker, end + 1) >= 0):
        fail(f"README markers are duplicated in {path}")
    start = begin + len(begin_marker)
    return text[:start] + "\n" + block + text[end:]


def update_marked_blocks(path: Path, blocks: list[tuple]) -> None:
    """Replace the marked README blocks in one read/write."""
    text = path.read_text(encoding="utf-8")
    for begin_marker, end_marker, block in blocks:
        text = _replace_marked_block(text, begin_marker, end_marker, block,
                                     path)
    path.write_text(text, encoding="utf-8")


def update_marked_block(path: Path, begin_marker: str, end_marker: str,
                        block: str) -> None:
    """Replace one marked block in the README."""
    update_marked_blocks(path, [(begin_marker, end_marker, block)])


def _write_report_csv(path: Path, rows: list[tuple]) -> None:
    """Write one wide row per recorded run, with the per-case gate metrics.

    Every run in the report is exported, including dirty and failed ones; the
    `dirty` / `status` columns let a consumer select clean measurements.
    """
    case_ids = sorted(
        {case_id for _, run, _, _ in rows for case_id in run.get("cases", {})},
        key=_case_order)
    header = ["created_at", "run_id", "tier", "commit", "dirty", "status",
              "score", "gate_status", "gate_baseline_id", "promotable",
              "parity"]
    for case_id in case_ids:
        header += [f"{case_id}_{metric}" for metric in GATE_METRICS]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        for _, run, score, gate in rows:
            gate = gate or {}
            code = run.get("code", {})
            values = [
                run.get("created_at", ""),
                run.get("run_id", ""),
                run.get("suite", {}).get("tier", ""),
                code.get("commit") or "",
                str(bool(code.get("dirty"))).lower(),
                run.get("status", ""),
                "" if score is None else f"{score:.6f}",
                gate.get("status", ""),
                gate.get("baseline_id", ""),
                "" if "promotable" not in gate else str(
                    bool(gate["promotable"])).lower(),
                gate.get("parity", ""),
            ]
            for case_id in case_ids:
                stats = run.get("cases", {}).get(case_id, {}).get("stats", {})
                for metric in GATE_METRICS:
                    median = stats.get(metric, {}).get("median")
                    if isinstance(median, float) and median.is_integer():
                        median = int(median)
                    values.append(median)
            writer.writerow(values)


def command_report(args) -> int:
    results = Path(args.results)
    if not results.is_dir():
        fail(f"results directory not found: {results}", EXIT_SKIP)
    baseline = read_baseline(Path(args.baseline)) if args.baseline else None
    rows = []
    for path in sorted(results.glob("*/run.json")):
        try:
            run = read_json(path)
        except BenchError:
            continue
        if run.get("schema") != RUN_SCHEMA:
            continue
        if run.get("purpose", "measure") != "measure":
            continue
        score = None
        if baseline is not None and _tier_mismatch(run, baseline) is None:
            score = _score(baseline["tiers"][run["suite"]["tier"]], run)
        gate = (_gate_for_run(path, run.get("run_id"))
                if args.csv or args.readme else None)
        rows.append((run.get("created_at", ""), run, score, gate))
    rows.sort(key=lambda row: row[0])
    print("created_at            tier      commit     dirty  score   status")
    for created, run, score, _ in rows:
        commit = (run.get("code", {}).get("commit") or "nogit")[:8]
        score_text = "n/a" if score is None else f"{score:.4f}"
        print(f"{created:20s} {run['suite']['tier']:9s} {commit:10s} "
              f"{str(run['code']['dirty']):5s} {score_text:7s} {run.get('status')}")
    if args.csv:
        # The tuning tier records accepted iterations only; an implement
        # stage's dirty trial run is not an accepted result and stays out of
        # the committed CSV (the text report and the run tree keep it).
        csv_rows = [
            row for row in rows
            if not (row[1].get("suite", {}).get("tier") == "tuning"
                    and row[1].get("code", {}).get("dirty"))]
        _write_report_csv(Path(args.csv), csv_rows)
        print(f"csv: {args.csv}", file=sys.stderr)
    if args.readme:
        reference = load_llama_reference(Path(args.llama_reference))
        serving = load_serving_reference(Path(args.serving_reference))
        run = readout_row(rows, baseline, args.readme_run)
        readme = Path(args.readme)
        update_marked_blocks(readme, [
            (README_BEGIN, README_END, readout_markdown(run, reference)),
            (SERVING_BEGIN, SERVING_END, serving_markdown(serving)),
        ])
        commit = (run.get("code", {}).get("commit") or "nogit")[:7]
        print(f"readme: {args.readme} run={run.get('run_id')} "
              f"commit={commit} created={run.get('created_at')}",
              file=sys.stderr)
    return EXIT_OK


def parity_entry_gate(entry: dict, status: str) -> bool:
    """Advisory entries waive comparator failures, never harness errors."""
    return entry.get("gate", True) or status == "error"


def parity_status(entries: list[dict]) -> str:
    """Aggregate the gate entries; an all-advisory suite fails closed."""
    gating = [entry for entry in entries if entry.get("gate", True)]
    return ("ok" if gating and all(entry["status"] == "pass"
                                   for entry in gating) else "failed")


def command_parity(args) -> int:
    suite = load_suite(args.suite)
    engine_build = Path(args.engine_build).resolve()
    engine = engine_build / "inference" / "instinct-cli"
    bench = Path(args.bench_build)
    logits_tool = bench / "benchmark" / "llama-logits"
    compare_tool = bench / "benchmark" / "benchmark-tool"
    server_tool = ROOT / "benchmark" / "harness" / "server_parity.py"
    if (not engine.is_file() or not logits_tool.is_file() or
            not compare_tool.is_file()):
        fail("parity tools are missing; build benchmark E2E and the engine",
             EXIT_SKIP)
    # Fail before the sweep if the contract schema itself is unusable.
    _schema(PARITY_SCHEMA_PATH)
    out = Path(args.out) if args.out else (
        DEFAULT_RESULTS / f"parity-{utc_stamp()}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    log_dir = out.parent / (out.stem + "-logs")
    log_dir.mkdir(exist_ok=True)
    env = os.environ.copy()
    env["BACKEND"] = args.backend
    env["INFERENCE_BUILD_DIR"] = str(engine_build)
    env["BENCH_BUILD_DIR"] = str(Path(args.bench_build).resolve())
    code = git_info()
    build = build_info(engine, engine_build)
    unattested = attestation_mismatch(build, code)
    if unattested is not None:
        fail(f"cannot attest this commit: {unattested}; rebuild the engine "
             "build tree", EXIT_STALE)
    model_sha = model_sha256(Path(args.model))
    env["MODEL_SHA256"] = model_sha
    entries = []
    # Only the aggregate status feeds the gate; stop at the first gate failure
    # so CI does not load the 27B model for the remaining entries.
    stop = False
    for kind in PARITY_KINDS:
        if stop:
            break
        for entry in suite.get("parity", {}).get(kind, []):
            tokens = token_csv(prompt_tokens(entry["prompt"]))
            entry_env = env.copy()
            if kind == "logits":
                command = [str(ROOT / "benchmark" / "compare_logits.sh"),
                           str(args.model), tokens, str(entry["atol"]),
                           str(entry["rtol"])]
                artifact_path = log_dir / f"{entry['id']}.compare.json"
                # compare_logits.sh forwards this to `benchmark-tool compare`,
                # which writes the report recorded in the entry below.
                entry_env["PARITY_JSON_OUT"] = str(artifact_path)
            elif kind == "generation":
                command = [str(ROOT / "benchmark" / "compare_generation.sh"),
                           str(args.model), tokens, str(entry["n_tokens"])]
                artifact_path = log_dir / f"{entry['id']}.compare.json"
                entry_env["PARITY_JSON_OUT"] = str(artifact_path)
            else:
                artifact_path = log_dir / f"{entry['id']}.json"
                command = [sys.executable, str(server_tool),
                           "--model", str(args.model),
                           "--engine-build", str(engine_build),
                           "--backend", args.backend,
                           "--tokens", tokens,
                           "--max-new-tokens", str(entry["n_tokens"]),
                           "--prefill-chunk", str(entry["prefill_chunk"]),
                           "--out", str(artifact_path)]
                if "score" in entry:
                    for continuation in entry["score"]["continuations"]:
                        command += [
                            "--score-continuation",
                            token_csv(prompt_tokens(continuation)),
                        ]
                if "samples" in entry:
                    command += ["--samples-config",
                                json.dumps(entry["samples"])]
                if "cache" in entry:
                    cache = entry["cache"]
                    command += [
                        "--cache-tokens", str(cache["tokens"]),
                        "--cache-entries", str(cache["entries"]),
                    ]
            log_path = log_dir / f"{entry['id']}.log"
            try:
                result = subprocess.run(command, env=entry_env, text=True,
                                        capture_output=True, timeout=args.timeout_s)
                log_path.write_text(result.stdout + result.stderr, encoding="utf-8")
                status = "pass" if result.returncode == 0 else "fail"
                exit_code = result.returncode
                error_text = None
            except (OSError, subprocess.TimeoutExpired) as error:
                status = "error"
                exit_code = None
                error_text = str(error)
            record = {"id": entry["id"], "kind": kind, "status": status,
                      "log": str(log_path)}
            if exit_code is not None:
                record["exit_code"] = exit_code
            if error_text is not None:
                record["error"] = error_text
            # Per-entry embedded documents: attached when present, otherwise the
            # entry is downgraded to an error (each reader owns its requiredness).
            if kind == "server":
                payload, payload_error = parity_artifact(artifact_path, status)
                key = "artifact"
            else:
                payload, payload_error = compare_report(artifact_path, status,
                                                        kind)
                key = "compare"
            if payload is not None:
                record[key] = payload
            if payload_error is not None:
                status = "error"
                record["status"] = "error"
                record["error"] = payload_error
            gate = parity_entry_gate(entry, status)
            record["gate"] = gate
            entries.append(record)
            if status != "pass" and gate:
                stop = True
                break
    status = parity_status(entries)
    parity = {"schema": PARITY_SCHEMA, "created_at": utc_now(),
              "suite": {"id": suite["id"], "version": suite["version"],
                        "file_sha256": sha256_file(args.suite),
                        "parity_sha256": parity_digest(suite)},
              "model_sha256": model_sha, "backend": args.backend,
              "code": code, "build": build,
              "bench_build": str(Path(args.bench_build).resolve()),
              "status": status, "entries": entries}
    validate_parity(parity)
    write_json(out, parity)
    print(f"parity: {out} status={status}")
    for entry in entries:
        print(f"  {entry['id']}: {entry['status']}")
    return EXIT_OK if status == "ok" else EXIT_REGRESSION


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="measure a suite tier")
    run.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    run.add_argument("--tier", default="smoke")
    run.add_argument("--model", required=True)
    run.add_argument("--cli", default=str(ROOT / DEFAULT_CLI))
    run.add_argument("--backend", default="cuda", choices=("cuda",))
    run.add_argument("--build-dir", type=Path)
    run.add_argument("--reps", type=int)
    run.add_argument("--prefill-chunk", type=int)
    run.add_argument("--out", type=Path, default=DEFAULT_RESULTS)
    run.add_argument("--baseline", type=Path)
    run.add_argument("--parity", type=Path)
    run.add_argument("--handoff-out", type=Path,
                     help="write an instinct-handoff.v1 pointer to this run's "
                          "artifacts (for rsi/inference/loop.py)")
    run.add_argument("--allow-dirty", action="store_true")
    run.add_argument("--allow-busy-gpu", action="store_true")
    run.add_argument("--no-confirm", dest="confirm", action="store_false")
    run.add_argument("--timeout-s", type=int, default=3600)
    run.set_defaults(confirm=True, func=command_run)

    gate = sub.add_parser("gate", help="compare a run to a baseline")
    gate.add_argument("--run", required=True)
    gate.add_argument("--baseline", required=True)
    gate.add_argument("--confirm-run")
    gate.add_argument("--parity")
    gate.add_argument("--allow-dirty", action="store_true")
    gate.add_argument("--out", type=Path)
    gate.set_defaults(func=command_gate)

    accept = sub.add_parser("accept", help="accept two clean runs as a baseline tier")
    accept.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    accept.add_argument("--run", action="append", required=True)
    accept.add_argument("--out", required=True)
    accept.add_argument("--baseline-id", required=True)
    accept.add_argument("--tolerance", type=float, default=0.03)
    accept.set_defaults(func=command_accept)

    report = sub.add_parser("report", help="print recorded run history")
    report.add_argument("--results", default=str(DEFAULT_RESULTS))
    report.add_argument("--baseline")
    report.add_argument("--csv", help="also write a wide CSV, one row per run")
    report.add_argument("--readme",
                        help="rewrite the marked readout table in this README")
    report.add_argument("--readme-run",
                        help="run id for --readme (default: latest clean "
                             "gate-pass standard run)")
    report.add_argument("--llama-reference",
                        default=str(DEFAULT_LLAMA_REFERENCE),
                        help="pinned llama.cpp reference JSON for --readme")
    report.add_argument("--serving-reference",
                        default=str(DEFAULT_SERVING_REFERENCE),
                        help="committed batched-serving readout JSON for "
                             "--readme")
    report.set_defaults(func=command_report)

    parity = sub.add_parser("parity", help="run suite parity workflows")
    parity.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    parity.add_argument("--model", required=True)
    parity.add_argument("--engine-build", default=str(ROOT / "build-cuda-release"))
    parity.add_argument("--bench-build", default=str(ROOT / "build-bench"))
    parity.add_argument("--backend", default="cuda", choices=("cuda",))
    parity.add_argument("--out", type=Path)
    parity.add_argument("--timeout-s", type=int, default=1800)
    parity.set_defaults(func=command_parity)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except BenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return error.code
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
