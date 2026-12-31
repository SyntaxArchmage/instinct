#!/usr/bin/env python3
"""End-to-end replay of one user's agent sessions against instinct and the baselines.

Sessions are sampled from the request records of benchmark/data/workload_a (interactive
agents only) and keep their turn order, prompt growth and output lengths; token
content is synthetic. Every engine gets its own generated tokens written into
the next prompt of the session, as in a real agent loop. Requests are issued
closed-loop on `--lanes` concurrent sessions; idle time is skipped.

The replay mechanics (fixtures, instinct server launch) are those of the
engine's benchmark/harness/agentx_replay.py.

    python3 -I benchmark/harness/serving_lib/replay.py --records benchmark/data/workload_a/traj.jsonl \
        --code . --model <gguf> --engine llama --llama-server <path> --out replay-llama.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path


PAGED = {"backend": "paged_radix", "cache_generated_tokens": True}

INSTINCT_CONFIGS = {
    # For a capped card: one block pool, shared prefixes stored once.
    "paged": {**PAGED, "pending_dedup": True},
    "paged-noshare": {**PAGED, "shared_prefix_snapshot": False},
    "paged-nogen": {**PAGED, "cache_generated_tokens": False, "pending_dedup": True},
    "paged-host": {**PAGED, "pending_dedup": True, "kv_tier": "host_offload"},
    "paged-host-noshare": {**PAGED, "shared_prefix_snapshot": False, "kv_tier": "host_offload"},
    "paged-host-nogen": {**PAGED, "cache_generated_tokens": False, "pending_dedup": True,
                         "kv_tier": "host_offload"},
    # "paged-host" that also takes the state of a resident prompt differing from
    # the request's opening in at most 8 places.
    "paged-host-approx": {**PAGED, "pending_dedup": True, "kv_tier": "host_offload",
                          "approx_reuse_mismatches": 8},
    "nocache": None,
    "default": {},
    "generated": {"cache_generated_tokens": True},
    "full": {"cache_generated_tokens": True, "kv_tier": "host_offload"},
    "full-async": {"cache_generated_tokens": True, "kv_tier": "host_offload", "async_offload": True},
}


def shared_prefix_tokens(records: list[dict]) -> dict[str, int]:
    """Per agent, the static part of its prompts (system prompt and tools): the
    lower quartile of what the first request of a stream read from the provider's
    cache, over the streams where it read anything."""
    firsts: dict = {}
    for r in records:
        key = (r["source"], r["stream"])
        if not r["sub"] and r["start"] is not None and (key not in firsts or r["start"] < firsts[key]["start"]):
            firsts[key] = r
    hits: dict = {}
    for r in firsts.values():
        if r["cached"] > 0:
            hits.setdefault(r["source"], []).append(r["cached"])
    return {source: sorted(v)[len(v) // 4] for source, v in hits.items()}


def owner_traces(records: str, path: Path, sessions: int, requests: int, window: int, seed: int,
                 share: bool) -> None:
    """Write sampled sessions in the AgentX JSONL layout the harness loads.

    With `share`, sessions of one agent start with the same blocks (negative
    ids), as many as that agent's static prompt part."""
    with open(records) as f:
        parsed = [json.loads(line) for line in f]
    streams = {}
    for r in parsed:
        if (not r["source"].startswith("orchestrated-") and not r["sub"]
                and r["start"] is not None and r["end"] is not None):
            streams.setdefault((r["source"], r["stream"]), []).append(r)
    eligible = []
    for key in sorted(streams):
        reqs = sorted(streams[key], key=lambda r: r["start"])
        head = [r for r in reqs if r["in"] <= window][:requests]
        if len(head) == requests and head[0]["in"] >= 4096:
            eligible.append((key[0], head))
    picked = random.Random(seed).sample(eligible, sessions)
    shared = shared_prefix_tokens(parsed) if share else {}
    agents = sorted(shared)
    print(f"{len(eligible)} eligible sessions, {len(picked)} sampled; shared prefix {shared}", flush=True)
    with open(path, "w") as f:
        for index, (source, reqs) in enumerate(picked):
            blocks = min(shared.get(source, 0), reqs[0]["in"]) // 64
            ids = [-(agents.index(source) * 1_000_000 + j + 1) for j in range(blocks)] if blocks else []
            next_id, previous, rows = 0, 0, []
            for r in reqs:
                if r["in"] < 0.7 * previous:
                    ids = ids[:reqs[0]["in"] // 64]
                previous = r["in"]
                need = r["in"] // 64
                if need > len(ids):
                    ids += range(next_id, next_id + need - len(ids))
                    next_id = ids[-1] + 1
                rows.append({"t": r["start"] - reqs[0]["start"], "in": r["in"], "out": r["out"],
                             "hash_ids": ids[:need], "api_time": r["end"] - r["start"]})
            f.write(json.dumps({"id": f"owner-{index}", "requests": rows}) + "\n")


def share_blocks(har) -> None:
    """Make a negative block id mean the same tokens in every session."""
    own = har.block_tokens

    def block_tokens(trace, block_id):
        if block_id < 0:
            return own({"index": 1000, "bs": trace["bs"]}, -block_id)
        return own(trace, block_id)
    har.block_tokens = block_tokens


def share_leading_blocks(traces: list) -> None:
    """Keep the prefixes AgentX sessions have in common. A block id names the
    same content across sessions, but the harness generates tokens per session;
    ids leading two or more sampled sessions become negative, which
    `share_blocks` gives the same tokens everywhere."""
    seen: dict = {}
    for trace in traces:
        ids = trace["reqs"][0]["ids"]
        for end in range(1, len(ids) + 1):
            seen.setdefault(tuple(ids[:end]), set()).add(trace["index"])
    shared = []
    for trace in traces:
        ids = trace["reqs"][0]["ids"]
        length = 0
        while length < len(ids) and len(seen[tuple(ids[:length + 1])]) > 1:
            length += 1
        lead = ids[:length]
        for r in trace["reqs"]:
            same = 0
            while same < len(lead) and same < len(r["ids"]) and r["ids"][same] == lead[same]:
                same += 1
            r["ids"] = [-(i + 1) for i in r["ids"][:same]] + r["ids"][same:]
        shared.append(length)
    print(f"leading blocks shared with another session: {sorted(shared)}", flush=True)


def stream(url: str, body: bytes, content_type: str, timeout: float) -> dict:
    """POST a streaming completion and time it at the client, the same way for
    both engines: first token, token spacing, last byte."""
    request = urllib.request.Request(url, body, {"Content-Type": content_type})
    tokens, arrivals, final = [], [], {}
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        for line in reply:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            event = json.loads(payload)
            if "error" in event:
                raise RuntimeError(f"request failed: {event['error']}")
            if "output_ids" in event:
                got = event["output_ids"]
                final = event["meta_info"]
            elif "choices" in event:
                got = [token for choice in event["choices"] for token in choice.get("token_ids") or []]
                if event.get("usage"):
                    final = event["usage"]
            else:
                got = [event["token"]] if "token" in event else event.get("tokens") or []
            if got:
                arrivals.append(time.perf_counter())
                tokens += got
            if "timings" in event:
                final = event["timings"]
    if not tokens or not final:
        raise RuntimeError("stream ended without tokens or timings")
    gaps = [b - a for a, b in zip(arrivals, arrivals[1:])]
    return {"tokens": tokens, "timings": final,
            "measured": {"start": started, "latency": time.perf_counter() - started,
                         "ttft": arrivals[0] - started,
                         "tpot": (arrivals[-1] - arrivals[0]) / (len(tokens) - 1) if len(tokens) > 1 else None,
                         "max_gap": max(gaps) if gaps else None,
                         "digest": hashlib.sha1(",".join(map(str, tokens)).encode()).hexdigest()[:16]}}


def schedule(har, traces: list, interleave: bool):
    """A lane's requests: one session after the other, or, when interleaved,
    one request from each of its sessions in turn (a user switching tasks)."""
    sessions = [(t, har.TraceState(t)) for t in traces]
    if not interleave:
        for trace, state in sessions:
            for i, req in enumerate(trace["reqs"]):
                yield trace, state, i, req
        return
    for i in range(max((len(t["reqs"]) for t in traces), default=0)):
        for trace, state in sessions:
            if i < len(trace["reqs"]):
                yield trace, state, i, trace["reqs"][i]


def llama_lane(har, port: int, traces: list, records: list, lock, interleave: bool) -> None:
    for trace, state, i, req in schedule(har, traces, interleave):
        tokens = state.tokens(req)
        reply = stream(f"http://127.0.0.1:{port}/completion", json.dumps({
            "prompt": tokens, "n_predict": req["out_s"], "ignore_eos": True, "temperature": 0,
            "top_k": 1, "cache_prompt": True, "return_tokens": True, "stream": True}).encode(),
            "application/json", 900)
        state.write_output(req, len(tokens), reply["tokens"])
        with lock:
            records.append({"trace": trace["index"], "req": i, "len": len(tokens),
                            "out": len(reply["tokens"]), "computed": reply["timings"]["prompt_n"],
                            **reply["measured"]})


def interleaved_instinct_lane(har, interleave: bool):
    """The harness's run_lane, without idle time and timed at the client."""
    def run_lane(port, traces, args, records, lock, reference_outputs):
        for trace, state, i, req in schedule(har, traces, interleave):
            tokens = state.tokens(req)
            body = har.bench.generate_body(har.bench.token_csv(tokens), req["out_s"], 1,
                                           eos=-1, temperature=0.0, stream=True).encode()
            reply = stream(f"http://127.0.0.1:{port}/generate", body,
                           "application/x-www-form-urlencoded", args.request_timeout_s)
            state.write_output(req, len(tokens), reply["tokens"])
            with lock:
                records.append({"trace": trace["index"], "req": i, "len": len(tokens),
                                "out": len(reply["tokens"]), "cache_n": reply["timings"]["cache_n"],
                                **reply["measured"]})
    return run_lane


class Sampler:
    """Card power, utilization and memory, and the server's host memory, once a
    second while a run is in progress."""

    def __init__(self, port: int):
        self.port, self.samples, self.stop = str(port), [], threading.Event()
        self.card = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        self.thread = threading.Thread(target=self.run, daemon=True)

    def server_rss_mib(self) -> int:
        for proc in Path("/proc").glob("[0-9]*"):
            try:
                argv = (proc / "cmdline").read_bytes().split(b"\0")
                if argv[0].endswith(b"-server") and self.port.encode() in argv:
                    for line in (proc / "status").read_text().splitlines():
                        if line.startswith("VmRSS:"):
                            return int(line.split()[1]) // 1024
            except OSError:
                continue
        return 0

    def run(self) -> None:
        while not self.stop.wait(1.0):
            power, util, memory = subprocess.check_output(
                ["nvidia-smi", "-i", self.card, "--query-gpu=power.draw,utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits"], text=True).split(",")
            self.samples.append({"t": time.perf_counter(), "power_w": float(power), "util": int(util),
                                 "memory_mib": int(memory), "server_rss_mib": self.server_rss_mib()})

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()


def framework_lane(har, port, traces, records, lock, interleave, engine):
    for trace, state, index, request in schedule(har, traces, interleave):
        tokens = state.tokens(request)
        length = request["out_s"]
        if engine == "sglang":
            endpoint = "generate"
            body = {"input_ids": tokens, "stream": True, "sampling_params": {
                "max_new_tokens": length, "temperature": 0, "ignore_eos": True}}
        else:
            endpoint = "v1/completions"
            body = {"model": "replay", "prompt": tokens, "temperature": 0, "max_tokens": length,
                    "add_special_tokens": False, "ignore_eos": True, "return_token_ids": True,
                    "stream": True, "stream_options": {"include_usage": True}}
        reply = stream(f"http://127.0.0.1:{port}/{endpoint}", json.dumps(body).encode(), "application/json", 900)
        usage = reply["timings"]
        if len(reply["tokens"]) != length or usage["prompt_tokens"] != len(tokens):
            raise RuntimeError(f"{engine} changed the prompt or generation length at request {index}")
        cached = (usage.get("prompt_tokens_details") or usage).get("cached_tokens")
        if cached is not None and not 0 <= cached <= len(tokens):
            raise RuntimeError(f"{engine} did not report a valid prefix length")
        state.write_output(request, len(tokens), reply["tokens"])
        with lock:
            records.append({"trace": trace["index"], "req": index, "len": len(tokens), "out": length,
                            "computed": len(tokens) - cached if cached is not None else None, **reply["measured"]})


def check_precision(args, log: Path) -> None:
    """Stops a Qwen3.8 framework run that stores FP8 KV or does not complete a
    known prompt, so neither can produce a result file."""
    prompt, paris = [760, 6511, 314, 9338, 369], 11751  # "The capital of France is", " Paris"
    if args.engine == "sglang":
        endpoint, body = "generate", {"input_ids": prompt, "stream": True,
                                      "sampling_params": {"max_new_tokens": 8, "temperature": 0}}
    else:
        endpoint, body = "v1/completions", {"model": "replay", "prompt": prompt, "temperature": 0,
                                            "max_tokens": 8, "add_special_tokens": False,
                                            "return_token_ids": True, "stream": True,
                                            "stream_options": {"include_usage": True}}
    reply = stream(f"http://127.0.0.1:{args.port}/{endpoint}", json.dumps(body).encode(), "application/json", 900)
    if paris not in reply["tokens"]:
        raise RuntimeError(f"{args.engine} completed the probe prompt with {reply['tokens']}")
    if found := re.search(r"float8|kv_cache=fp8|runs FP8 KV", log.read_text(errors="replace")):
        raise RuntimeError(f"{args.engine} uses FP8 ({found[0]}), see {log}")


def server_command(args):
    host = args.framework_host_gib
    # The compressed-tensors checkpoint is BF16; SGLang's fused norm kernel rejects a FP16 override.
    # KV and recurrent states stay at the precision of the other engines (16-bit KV, f32 state):
    # the model view drops the checkpoint's FP8 KV directive, and vLLM's default state is BF16.
    dtype = "bfloat16" if "INT4" in args.model.name else "float16"
    if args.engine == "sglang":
        command = [str(args.server.parent / "python"), "-m", "sglang.launch_server", "--model-path", str(args.model),
                   "--host", "127.0.0.1", "--port", str(args.port), "--context-length", "32768", "--dtype", dtype,
                   "--skip-tokenizer-init", "--incremental-streaming-output", "--mem-fraction-static", "0.91" if host else "0.85",
                   "--max-running-requests", "2" if host else "16", "--cuda-graph-max-bs-decode", "2" if host else "16"]
        if host:
            command += ["--enable-hierarchical-cache", "--hicache-size", str(host), "--language-only",
                        "--chunked-prefill-size", "2048", "--cuda-graph-backend-prefill", "disabled",
                        "--mamba-full-memory-ratio", "0.35"]
        if args.model.suffix == ".gguf":
            command += ["--load-format", "gguf", "--quantization", "gguf"]
        if "INT4" in args.model.name:
            command += ["--mamba-ssm-dtype", "float32"]
        return command
    if args.engine == "vllm":
        utilization = "0.27" if os.environ.get("VRAM_CAP_MIB") == "24564" else "0.54"
        command = [str(args.server), "serve", str(args.model), "--served-model-name", "replay", "--host", "127.0.0.1",
                   "--port", str(args.port), "--max-model-len", "32768", "--max-num-seqs", "2" if host else "16",
                   "--dtype", dtype, "--gpu-memory-utilization", "0.285" if host else utilization,
                   "--enable-prefix-caching", "--enable-prompt-tokens-details"]
        if host:
            command += ["--language-model-only", "--kv-offloading-size", str(host), "--kv-offloading-backend",
                        "native", "--max-num-batched-tokens", "2048"]
        if "INT4" in args.model.name:
            command += ["--mamba-ssm-cache-dtype", "float32"]
        return command
    command = [str(args.llama_server), "-m", str(args.model), "-ngl", "999", "-fa", "on",
               "--port", str(args.port), "--host", "127.0.0.1", "--cache-ram", str(args.llama_cache_mib),
               "--no-webui"]
    if args.llama_split_slots:
        command += ["-np", str(args.llama_split_slots), "--no-kv-unified",
                    "-c", str(args.llama_split_slots * args.llama_slot_tokens)]
    else:
        command += ["-np", str(args.llama_slots or args.lanes), "--kv-unified", "-c", str(args.device_tokens)]
    command += shlex.split(args.llama_args)
    return command


def run_baseline(har, args, traces: list) -> list:
    log = open(args.out.with_suffix(".server.log"), "wb")
    command = server_command(args)
    env = dict(os.environ)
    if args.engine != "llama":
        env.update(HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", TOKENIZERS_PARALLELISM="false")
        env["PATH"] = str(args.server.parent) + os.pathsep + env["PATH"]
    if args.engine == "vllm":
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent / "shims")
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
    records, lock = [], threading.Lock()
    try:
        deadline = time.monotonic() + (600 if args.engine == "llama" else 1800)
        while True:
            if process.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"{args.engine} failed to start, see {log.name}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2)
                break
            except OSError:
                time.sleep(1)
        if args.engine != "llama" and "INT4" in args.model.name:
            check_precision(args, Path(log.name))
        target = llama_lane if args.engine == "llama" else framework_lane
        extra = () if args.engine == "llama" else (args.engine,)
        threads = [threading.Thread(target=target,
                                    args=(har, args.port, traces[i::args.lanes], records, lock, args.interleave, *extra))
                   for i in range(args.lanes)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        process.terminate()
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        log.close()
    return records


def add_volatile_field(har, traces: list, count: int, at: int = 200) -> None:
    """Overwrites `count` tokens at position `at` with a value of the request's
    own, as a clock in the system prompt would: a substitution early in an
    otherwise appended prompt."""
    plain = har.TraceState.tokens
    requests = (req for trace in traces for req in trace["reqs"])
    for index, request in enumerate(requests):
        request["field_offset"] = index * count

    def tokens(state, req):
        out = plain(state, req)
        if len(out) >= at + count:
            first = req["field_offset"]
            out[at:at + count] = [har.VOCAB_LO + (first + j) % har.VOCAB_SPAN for j in range(count)]
        return out

    har.TraceState.tokens = tokens


def run_instinct(har, args, traces: list) -> list:
    config = INSTINCT_CONFIGS[args.engine_config]
    # The harness states budgets in unscaled 64-token blocks.
    ns = argparse.Namespace(
        server=args.server, model=args.model, port=args.port, lanes=args.lanes, scale=args.scale,
        device_blocks=args.device_tokens * args.scale // 64,
        host_blocks=args.host_tokens * args.scale // 64, pin_s=0, idle_cap_s=0.0, idle_scale=0.0,
        startup_timeout_s=900, request_timeout_s=900, dump=None)
    # Always this lane: the harness's own does not keep the engine's timings.
    har.run_lane = interleaved_instinct_lane(har, args.interleave)
    if config and config.get("backend") == "paged_radix":
        config = {**config, "paged_reserve_mib": args.paged_reserve_mib}
    if args.cache_entries:
        # Each cached entry also holds a recurrent state outside the pool; a
        # later flag overrides the harness's entry limit.
        start = har.bench.start_server
        har.bench.start_server = lambda command, *rest: start(
            command + ["--prefill-cache-entries", str(args.cache_entries)], *rest)
    result = har.run_config(ns, args.engine_config, config, traces)
    for line in result["log"].splitlines():
        if line.startswith("paged KV pool:"):
            print(line, flush=True)
    for r in result["records"]:
        r["computed"] = r["len"] - r.pop("cache_n")
    args.out.with_suffix(".server.log").write_text(result["log"])
    return result["records"]


def provenance(args) -> dict:
    """What produced a result: engine source and binary, card, command line."""
    def run(*command: str) -> str:
        done = subprocess.run(command, capture_output=True, text=True)
        return (done.stdout + done.stderr).strip()

    def digest(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    binary = args.llama_server if args.engine == "llama" else args.server
    extra = {}
    if args.engine in ("sglang", "vllm"):
        extra["server_command"] = server_command(args)
        extra["package_version"] = run(str(binary.parent / "python"), "-c",
                                       f"import importlib.metadata; print(importlib.metadata.version('{args.engine}'))")
    manifest = (args.model if args.model.is_dir() else args.model.parent) / ".verified"
    if manifest.is_file():
        extra["weight_sha256"] = json.loads(manifest.read_text())
    if args.fixture:
        extra["fixture_sha256"] = digest(args.fixture.read_bytes())
    return {"date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "argv": sys.argv,
            "replay_py_sha256": digest(Path(__file__).read_bytes()),
            "engine_commit": run("git", "-C", str(args.code), "rev-parse", "HEAD"),
            "engine_diff_sha256": digest(run("git", "-C", str(args.code), "diff", "HEAD").encode()),
            "server_sha256": digest(binary.read_bytes()), **extra,
            "llama_version": run(str(args.llama_server), "--version") if args.llama_server else None,
            "gpu": run("nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0],
                       "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader")}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--records", help="owner trajectories; required for --workload owner")
    p.add_argument("--workload", choices=["owner", "agentx", "fixture"], default="owner")
    p.add_argument("--agentx", type=Path, help="AgentX traces.jsonl")
    p.add_argument("--fixture", type=Path,
                   help="already sampled owner sessions, as device_test.py exports them")
    p.add_argument("--code", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--engine", choices=["instinct", "llama", "sglang", "vllm"], required=True)
    p.add_argument("--framework-host-gib", type=int, default=0)
    p.add_argument("--engine-config", choices=list(INSTINCT_CONFIGS), default="default")
    p.add_argument("--server", type=Path)
    p.add_argument("--llama-server", type=Path)
    p.add_argument("--sessions", type=int, default=8)
    p.add_argument("--requests", type=int, default=30)
    p.add_argument("--lanes", type=int, default=4)
    p.add_argument("--scale", type=int, default=8)
    p.add_argument("--window", type=int, default=262144, help="largest unscaled prompt kept")
    p.add_argument("--device-tokens", type=int, default=131072, help="scaled KV tokens on the device")
    p.add_argument("--host-tokens", type=int, default=524288)
    p.add_argument("--llama-cache-mib", type=int, default=65536)
    p.add_argument("--llama-split-slots", type=int, default=0,
                   help="llama.cpp with this many slots of their own KV instead of one unified pool")
    p.add_argument("--llama-slot-tokens", type=int, default=36864)
    p.add_argument("--llama-slots", type=int, default=0,
                   help="slots of the unified pool; one per lane when unset")
    p.add_argument("--llama-args", default="", help="further llama-server flags")
    p.add_argument("--volatile", type=int, default=0,
                   help="tokens of the system prompt that change on every request")
    p.add_argument("--share", action="store_true",
                   help="sessions of one agent share its measured static prefix")
    p.add_argument("--paged-reserve-mib", type=int, default=8192)
    p.add_argument("--cache-entries", type=int, default=0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--port", type=int, default=18190)
    p.add_argument("--interleave", action="store_true",
                   help="each lane alternates between its sessions request by request")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    sys.path.insert(0, str(args.code.resolve() / "benchmark/harness"))
    import agentx_replay as har
    if "VRAM_CAP_MIB" in os.environ:
        # The cap is memory this run holds itself, which the harness would take
        # for another job and wait on.
        har.wait_gpu_idle = lambda *a, **k: None

    args.out.parent.mkdir(parents=True, exist_ok=True)
    origin = provenance(args)
    if args.engine in ("sglang", "vllm"):
        print(f"{args.engine} {origin['package_version']}: {shlex.join(origin['server_command'])}", flush=True)
    fixture = Path(tempfile.mkdtemp(prefix="replay-fixture-")) / "owner.jsonl"
    if args.share:
        share_blocks(har)
    if args.workload == "owner":
        owner_traces(args.records, fixture, args.sessions, args.requests, args.window, args.seed,
                     args.share)
    else:
        fixture = args.fixture if args.workload == "fixture" else args.agentx
    traces = har.load_traces(fixture, args.sessions, args.requests, args.requests, args.scale, args.window)
    if len(traces) != args.sessions:
        raise SystemExit(f"only {len(traces)} sessions have {args.requests} requests in the window")
    if args.workload == "agentx" and args.share:
        share_leading_blocks(traces)
    if args.volatile:
        add_volatile_field(har, traces, args.volatile)
    started = time.perf_counter()
    with Sampler(args.port) as sampler:
        records = (run_instinct if args.engine == "instinct" else run_baseline)(har, args, traces)
    wall = time.perf_counter() - started
    if len(records) != args.sessions * args.requests:
        raise SystemExit(f"incomplete replay: {len(records)} requests answered")

    latency = sorted(r["latency"] for r in records)
    total = sum(r["len"] for r in records)
    computed = [record["computed"] for record in records]
    processed = None if None in computed else sum(computed)
    summary = {
        "engine": args.engine, "config": args.engine_config if args.engine == "instinct" else "default",
        "requests": len(records), "prompt_tokens": total, "output_tokens": sum(r["out"] for r in records),
        "computed_prompt_tokens": processed,
        "computed_share": processed / total if processed is not None else None,
        "wall_s_with_startup": wall, "latency_sum_s": sum(latency),
        **{f"latency_p{q}_s": latency[min(len(latency) - 1, int(q / 100 * len(latency)))] for q in (50, 90, 99)},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()
                                             if k in ("workload", "sessions", "requests", "lanes", "scale",
                                                      "device_tokens", "host_tokens", "seed",
                                                      "interleave", "window", "share", "volatile", "llama_slots",
                                                      "llama_cache_mib", "paged_reserve_mib",
                                                      "cache_entries", "llama_args")},
                                    "summary": summary, "records": records, "provenance": origin,
                                    "samples": sampler.samples,
                                    "cap_mib": int(os.environ.get("VRAM_CAP_MIB", 0))}, indent=1))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
