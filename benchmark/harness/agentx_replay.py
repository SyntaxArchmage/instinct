#!/usr/bin/env python3
"""AgentX-derived replay: effect and correctness of every KV cache switch.

Replays the structure of real AgentX sessions (turn order, input growth, output
lengths, idle gaps, subagent requests) against instinct-server, once per
configuration, and reports hit rate, latency, and recomputed tokens. The same
run checks correctness: requests are deterministic (greedy, fixed output
length), so every configuration must generate exactly the tokens the cache-off
reference generated for the same request.

Content is synthetic but keeps the prefix relationships: a hash id always maps
to the same tokens within a trace, so two requests share exactly the blocks the
real ones share. A request's output tokens are written into the next request of
its stream where that request's new blocks begin, as in a real agent loop, so
caching generated tokens can hit. The reference run feeds its own outputs; every
other configuration feeds the reference's, so all configurations send identical
prompts and a divergence in one request cannot cascade into the next ones.

The engine prefills at about 560 tok/s, so every length is divided by `--scale`
(input, output, and the cache budgets), which keeps capacity pressure the same.
Concurrent tasks are lanes; each lane replays its traces back to back.

  python3 benchmark/harness/agentx_replay.py --model <gguf> \
      --server build-cuda-release/inference/instinct-server
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

DEFAULT_TRACES = Path(__file__).resolve().parents[1] / "data/agentx/traces.jsonl"
VOCAB_LO, VOCAB_SPAN = 1000, 100000
BLOCK = 64  # tokens per hash id in the corpus

# name -> kv-cache-config keys; "nocache" is the reference and runs cache off.
# "nocache-c96" is a noise control: no cache, only a different prefill chunk. The
# engine's prefill numerics depend on the chunk split (the same candidates moved
# by about 0.3 nats between chunk 128 and 96), and a cache hit changes the split,
# so token equality cannot be the criterion. A cached configuration is suspect
# only when it diverges clearly more often than this control does.
CONTROL_ARGS = {"nocache-c96": ["--prefill-chunk", "96"]}
PRESETS = {
    "nocache": None,
    "nocache-c96": None,
    "base": {"shared_prefix_snapshot": False},
    "generated": {"cache_generated_tokens": True},
    "snapshot": {"shared_prefix_snapshot": True},
    "host": {"kv_tier": "host_offload"},
    # Chunk size as a switch, on top of the base cache: the personal-agent
    # workload may prefer a different split, left to study later.
    "pin": {"semantic_pin": True},
    "dedup": {"pending_dedup": True},
    "lpm": {"schedule_policy": "lpm"},
    "chunk64": {"prefill_chunk": 64},
    "chunk256": {"prefill_chunk": 256},
    "all": {"cache_generated_tokens": True, "shared_prefix_snapshot": True,
            "kv_tier": "host_offload"},
}


def load_traces(path: Path, count: int, min_main: int, max_requests: int,
                scale: int, window: int) -> list[dict]:
    """The first `count` traces with enough main requests, cut to the first
    `max_requests` requests that fit the model window, lengths scaled down."""
    picked = []
    bs = BLOCK // scale
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            reqs = []
            for r in d["requests"]:
                if r.get("type") == "subagent":
                    for y in r["requests"]:
                        if y.get("hash_ids"):
                            reqs.append(dict(y, stream=("sub", r["agent_id"])))
                elif r.get("hash_ids"):
                    reqs.append(dict(r, stream="main"))
            markers = [r["t"] for r in d["requests"] if r.get("type") == "subagent"]
            reqs = sorted((r for r in reqs if r["in"] <= window), key=lambda r: r["t"])
            # The main request just before a subagent group is the parent that
            # then waits for its children: the request a semantic pin is for.
            for t in markers:
                parent = [r for r in reqs if r["stream"] == "main" and r["t"] <= t]
                if parent:
                    parent[-1]["pin"] = True
            if sum(r["stream"] == "main" for r in reqs) < min_main:
                continue
            reqs = reqs[:max_requests]
            for r in reqs:
                r["ids"] = r["hash_ids"]
                r["out_s"] = max(1, round(r["out"] / scale))
            for i, r in enumerate(reqs):          # successor within the same stream
                r["next"] = next((j for j in range(i + 1, len(reqs))
                                  if reqs[j]["stream"] == r["stream"]), None)
            picked.append({"id": d["id"], "index": len(picked), "bs": bs, "reqs": reqs})
            if len(picked) == count:
                break
    return picked


def block_tokens(trace: dict, block_id: int) -> list[int]:
    base = (trace["index"] * 1000003 + block_id) * 2654435761
    return [VOCAB_LO + (base + j * 40503) % VOCAB_SPAN for j in range(trace["bs"])]


class TraceState:
    """Per-trace token content: a block id's tokens, with generated tokens
    written over the blocks of the request that follows their producer."""

    def __init__(self, trace: dict):
        self.trace = trace
        self.override: dict[int, list[int]] = {}

    def tokens(self, req: dict) -> list[int]:
        out: list[int] = []
        for bid in req["ids"]:
            out += self.override.get(bid) or block_tokens(self.trace, bid)
        return out

    def write_output(self, produced: dict, prompt_len: int, output: list[int]) -> None:
        nxt = produced["next"]
        if nxt is None:
            return
        succ = self.trace["reqs"][nxt]
        bs = self.trace["bs"]
        for pos, tok in enumerate(output, start=prompt_len):
            j = pos // bs
            if j >= len(succ["ids"]):
                break
            bid = succ["ids"][j]
            tokens = self.override.get(bid) or block_tokens(self.trace, bid)
            tokens = list(tokens)
            tokens[pos - j * bs] = tok
            self.override[bid] = tokens


def run_lane(port: int, lane_traces: list[dict], args, records: list, lock,
             reference_outputs: dict | None) -> None:
    for trace in lane_traces:
        state = TraceState(trace)
        reqs = trace["reqs"]
        for i, req in enumerate(reqs):
            tokens = state.tokens(req)
            body = bench.generate_body(bench.token_csv(tokens), req["out_s"], 1,
                                       eos=-1, temperature=0.0)
            if req.get("pin"):
                body += f"&pin={args.pin_s}"
            body = body.encode()
            started = time.perf_counter()
            reply = bench.http_json(f"http://127.0.0.1:{port}/generate",
                                    args.request_timeout_s, body)[1]
            latency = time.perf_counter() - started
            fed = (reference_outputs or {}).get((trace["index"], i), reply["tokens"])
            state.write_output(req, len(tokens), fed)
            with lock:
                records.append({
                    "trace": trace["index"], "req": i, "len": len(tokens),
                    "out": len(reply["tokens"]), "latency": latency,
                    "cache_n": reply["timings"]["cache_n"], "tokens": reply["tokens"],
                    **({"prompt": tokens, "output": reply["tokens"]} if args.dump else {}),
                    "digest": hashlib.sha1(
                        ",".join(map(str, reply["tokens"])).encode()).hexdigest()[:16]})
            if i + 1 < len(reqs):
                gap = reqs[i + 1]["t"] - req["t"] - req.get("api_time", 0.0)
                time.sleep(min(max(0.0, gap), args.idle_cap_s) * args.idle_scale)


def wait_gpu_idle(timeout_s: float = 3600.0) -> None:
    """The card is shared with CI and other jobs; wait for it rather than abort a
    run that may be an hour in."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            bench.check_gpu_idle(bench.hardware_info())
            return
        except bench.BenchError as error:
            if time.monotonic() > deadline:
                raise
            print(f"waiting for the GPU: {error}", flush=True)
            time.sleep(30)


def run_config(args, name: str, keys, traces: list[dict],
               reference_outputs: dict | None = None) -> dict:
    port = args.port
    command = [str(args.server), "--model", str(args.model), "--backend", "cuda",
               "--port", str(port), "--max-concurrency", str(args.lanes),
               "--max-queued", "256"]
    command += CONTROL_ARGS.get(name, [])
    if keys is None:
        command += ["--prefill-cache-tokens", "0"]
    else:
        device = args.device_blocks * BLOCK // args.scale
        command += ["--prefill-cache-tokens", str(device), "--prefill-cache-entries", "256"]
        keys = dict(keys)
        if keys.get("kv_tier") == "host_offload":
            keys["host_cache_tokens"] = args.host_blocks * BLOCK // args.scale
        if keys:
            path = Path(tempfile.mkdtemp(prefix="agentx-replay-")) / "kvcfg.json"
            path.write_text(json.dumps({"schema": "kv-cache-config.v1", **keys}))
            command += ["--kv-cache-config", str(path)]
    wait_gpu_idle()
    process, log_path = bench.start_server(command, port, args.startup_timeout_s,
                                           f"agentx-replay-{name}-")
    records: list = []
    lock = threading.Lock()
    lanes = [traces[i::args.lanes] for i in range(args.lanes)]
    started = time.perf_counter()
    try:
        threads = [threading.Thread(target=run_lane, args=(port, lane, args, records, lock, reference_outputs))
                   for lane in lanes if lane]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        wall = time.perf_counter() - started
        bench.stop_server(process)
    log = Path(log_path).read_text(errors="replace")
    return {"name": name, "wall_s": wall, "records": records, "log": log}


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q / 100 * len(ordered)))]


def summarize(result: dict, reference: dict | None) -> dict:
    rec = result["records"]
    total = sum(r["len"] for r in rec)
    reused = sum(r["cache_n"] for r in rec)
    lat = [r["latency"] for r in rec]
    mismatch = 0
    first = None
    if reference is not None:
        for r in rec:
            if reference.get((r["trace"], r["req"])) != r["digest"]:
                mismatch += 1
                first = first or (r["trace"], r["req"])
    return {"name": result["name"], "requests": len(rec), "wall_s": result["wall_s"],
            "hit": reused / total, "recomputed_tokens": total - reused,
            "lat_mean": sum(lat) / len(lat), "lat_p50": percentile(lat, 50),
            "lat_p90": percentile(lat, 90), "lat_p99": percentile(lat, 99),
            "mismatch": mismatch, "first_mismatch": first}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--traces-file", type=Path, default=DEFAULT_TRACES)
    p.add_argument("--configs", nargs="*", default=list(PRESETS),
                   help=f"presets to run, reference first: {list(PRESETS)}")
    p.add_argument("--traces", type=int, default=4)
    p.add_argument("--min-main", type=int, default=40)
    p.add_argument("--max-requests", type=int, default=60)
    p.add_argument("--lanes", type=int, default=2, help="concurrent tasks")
    p.add_argument("--scale", type=int, default=16, choices=[1, 2, 4, 8, 16, 32, 64])
    p.add_argument("--device-blocks", type=int, default=7000, help="before scaling")
    p.add_argument("--host-blocks", type=int, default=16384, help="before scaling")
    p.add_argument("--pin-s", type=int, default=120,
                   help="pin hint sent with a parent request that precedes a subagent group")
    p.add_argument("--idle-cap-s", type=float, default=300.0)
    p.add_argument("--idle-scale", type=float, default=0.02)
    p.add_argument("--port", type=int, default=18083)
    p.add_argument("--startup-timeout-s", type=float, default=900)
    p.add_argument("--request-timeout-s", type=float, default=900)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--reference-file", type=Path, default=None,
                   help="save the nocache run's outputs here, or load them when nocache is "
                        "not among --configs, so the 20-minute reference runs only once")
    p.add_argument("--dump", type=Path, default=None,
                   help="write every request's prompt and output tokens here (debugging)")
    args = p.parse_args(argv)

    window = 262144
    traces = load_traces(args.traces_file, args.traces, args.min_main,
                         args.max_requests, args.scale, window)
    reqs = sum(len(t["reqs"]) for t in traces)
    tokens = sum(len(t["reqs"][i]["ids"]) * t["bs"] for t in traces
                 for i in range(len(t["reqs"])))
    print(f"{len(traces)} traces, {reqs} requests, {tokens} input tokens at 1/{args.scale}, "
          f"{args.lanes} lanes", flush=True)

    results, reference, reference_outputs, rows = [], None, None, []
    if args.reference_file and args.reference_file.exists() and "nocache" not in args.configs:
        saved = json.loads(args.reference_file.read_text())
        reference = {tuple(map(int, k.split(","))): v["digest"] for k, v in saved.items()}
        reference_outputs = {tuple(map(int, k.split(","))): v["tokens"] for k, v in saved.items()}
        print(f"reference outputs loaded from {args.reference_file}", flush=True)
    for name in args.configs:
        result = run_config(args, name, PRESETS[name], traces,
                            reference_outputs if name != "nocache" else None)
        if name == "nocache":
            reference = {(r["trace"], r["req"]): r["digest"] for r in result["records"]}
            reference_outputs = {(r["trace"], r["req"]): r["tokens"] for r in result["records"]}
            if args.reference_file:
                args.reference_file.parent.mkdir(parents=True, exist_ok=True)
                args.reference_file.write_text(json.dumps(
                    {f"{r['trace']},{r['req']}": {"digest": r["digest"], "tokens": r["tokens"]}
                     for r in result["records"]}))
        row = summarize(result, reference if name != "nocache" else None)
        rows.append(row)
        results.append(result)
        print(f"{row['name']:<10} wall {row['wall_s']:7.1f}s  hit {row['hit']:6.1%}  "
              f"lat mean {row['lat_mean']:.2f} p50 {row['lat_p50']:.2f} "
              f"p90 {row['lat_p90']:.2f} p99 {row['lat_p99']:.2f}  "
              f"recomputed {row['recomputed_tokens']}  mismatch {row['mismatch']}",
              flush=True)
    if args.dump:
        args.dump.write_text(json.dumps({r["name"]: r["records"] for r in results}))
    for r in results:
        for rec in r["records"]:
            rec.pop("tokens", None)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                        "rows": rows}, indent=2))
    control = next((r["mismatch"] for r in rows if r["name"] == "nocache-c96"), None)
    if control is None:
        print("no nocache-c96 control run: divergence cannot be judged against the noise floor")
        return 0
    print(f"noise floor: {control} request(s) diverge with only the prefill chunk changed")
    suspect = [r for r in rows if r["name"] not in ("nocache", "nocache-c96")
               and r["mismatch"] > max(2 * control, control + 2)]
    for r in suspect:
        print(f"SUSPECT: {r['name']} diverges on {r['mismatch']} request(s), "
              f"well above the noise floor; first at (trace, request) = {r['first_mismatch']}")
    return 1 if suspect else 0


if __name__ == "__main__":
    raise SystemExit(main())
