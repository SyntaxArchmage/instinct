#!/usr/bin/env python3
"""Fan-out experiment: N sibling requests arrive together and share a prefix.

Each trial sends `n` requests with a common `--prefix` token prefix and distinct
`--tail` suffixes, `--stagger-ms` apart, to a server that has not seen the prefix.
Reported per configuration: time until the last sibling is answered, mean
latency, and prompt tokens the server actually computed.

    python3 -I benchmark/harness/serving_lib/fanout.py --code <instinct checkout> --model <gguf> \
        --server <instinct-server> --llama-server <llama-server> --out data/fanout.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine_provenance import provenance  # noqa: E402


def tokens(start: int, count: int) -> list[int]:
    return [1000 + (start * 2654435761 + i * 40503) % 100000 for i in range(count)]


def trial(send, n: int, prefix: list[int], tail: int, seed: int, stagger: float) -> dict:
    results, lock = [], threading.Lock()

    def one(i: int) -> None:
        prompt = prefix + tokens(seed + 1 + i, tail)
        started = time.perf_counter()
        computed = send(prompt)
        with lock:
            results.append((time.perf_counter() - started, computed))

    threads = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    began = time.perf_counter()
    for t in threads:
        t.start()
        time.sleep(stagger)
    for t in threads:
        t.join()
    if len(results) != n:
        raise SystemExit(f"only {len(results)} of {n} siblings answered")
    return {"makespan_s": time.perf_counter() - began,
            "latency_mean_s": sum(r[0] for r in results) / n,
            "computed_tokens": sum(r[1] for r in results)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--code", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--llama-server", type=Path, required=True)
    p.add_argument("--fanout", type=int, nargs="*", default=[2, 4, 8])
    p.add_argument("--prefix", type=int, default=8192)
    p.add_argument("--tail", type=int, default=256)
    p.add_argument("--output", type=int, default=16)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--stagger-ms", type=float, default=50)
    p.add_argument("--port", type=int, default=18290)
    p.add_argument("--llama-cache-mib", type=int,
                   help="llama.cpp host prompt cache size; its own default when unset")
    p.add_argument("--engines", nargs="*", default=["llama.cpp", "llama.cpp-split", "instinct", "instinct+dedup"])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    sys.path.insert(0, str(args.code.resolve() / "benchmark/harness"))
    import bench

    url = f"http://127.0.0.1:{args.port}"

    def instinct_send(prompt):
        body = bench.generate_body(bench.token_csv(prompt), args.output, 1, eos=-1, temperature=0.0)
        reply = bench.http_json(url + "/generate", 900, body.encode())[1]
        return len(prompt) - reply["timings"]["cache_n"]

    def llama_send(prompt):
        body = json.dumps({"prompt": prompt, "n_predict": args.output, "ignore_eos": True,
                           "temperature": 0, "top_k": 1, "cache_prompt": True}).encode()
        request = urllib.request.Request(url + "/completion", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=900) as reply:
            return json.load(reply)["timings"]["prompt_n"]

    rows = []
    for name in args.engines:
        for n in args.fanout:
            samples = []
            if name.startswith("llama.cpp"):
                # One pool shared by all slots, or 36K tokens of its own per slot.
                kv = (["-c", str(36864 * n), "--no-kv-unified"] if name.endswith("split")
                      else ["-c", "131072", "--kv-unified"])
                if args.llama_cache_mib is not None:
                    kv += ["--cache-ram", str(args.llama_cache_mib)]
                log = tempfile.NamedTemporaryFile(prefix="fanout-llama-", delete=False)
                process = subprocess.Popen(
                    [str(args.llama_server), "-m", str(args.model), "-ngl", "999", "-fa", "on",
                     "--port", str(args.port), "-np", str(n), *kv,
                     "--no-webui"], stdout=log, stderr=subprocess.STDOUT)
                deadline = time.monotonic() + 600
                while True:
                    if process.poll() is not None or time.monotonic() > deadline:
                        raise SystemExit(f"llama-server failed, see {log.name}")
                    try:
                        urllib.request.urlopen(url + "/health", timeout=2)
                        break
                    except OSError:
                        time.sleep(1)
                send = llama_send
            else:
                command = [str(args.server), "--model", str(args.model), "--backend", "cuda",
                           "--port", str(args.port), "--max-concurrency", str(n), "--max-queued", "64",
                           "--prefill-cache-tokens", "131072", "--prefill-cache-entries", "256"]
                switches = ({"backend": "paged_radix", "cache_generated_tokens": True}
                            if name.startswith("instinct-paged") else {})
                if name.endswith("+dedup"):
                    switches["pending_dedup"] = True
                if switches:
                    config = Path(tempfile.mkdtemp()) / "kv.json"
                    config.write_text(json.dumps({"schema": "kv-cache-config.v1", **switches}))
                    command += ["--kv-cache-config", str(config)]
                process, _ = bench.start_server(command, args.port, 900, "fanout-")
                send = instinct_send
            try:
                send(tokens(7, 512))  # warm up kernels
                for k in range(args.trials):
                    # tokens() depends on its start only modulo 100000, and every
                    # trial needs a prefix the server has not seen.
                    seed = 100 * (k + 1)
                    samples.append(trial(send, n, tokens(seed, args.prefix), args.tail, seed,
                                         args.stagger_ms / 1000))
            finally:
                if name.startswith("llama.cpp"):
                    process.terminate()
                    process.wait()
                else:
                    bench.stop_server(process)
            row = {"engine": name, "fanout": n,
                   **{key: statistics.median(s[key] for s in samples) for key in samples[0]},
                   "samples": samples}
            rows.append(row)
            print(name, n, f"makespan {row['makespan_s']:.2f}s latency {row['latency_mean_s']:.2f}s "
                  f"computed {row['computed_tokens']}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"prefix": args.prefix, "tail": args.tail, "output": args.output,
                                    "trials": args.trials, "stagger_ms": args.stagger_ms,
                                    "provenance": provenance(args), "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
