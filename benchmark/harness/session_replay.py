#!/usr/bin/env python3
"""Personal-agent session replay for the M0 prefix-cache A/B.

Builds a deterministic fixture of sessions (append-only turns, a shared
system prefix per owner, idle gaps between turns) and replays it against
`instinct-server` over `/generate`, once with the prefill cache off and once
on. Records per-turn latency and the server's `/stats` snapshots.

Exploratory readout, not a gate. Fixture schema: `personal-agent-fixture.v1`
(see docs/design/22-personal-agent-kv-plan.md, M0).

  python3 benchmark/harness/session_replay.py --model <gguf> \
      --server build-cuda-release/inference/instinct-server \
      --sessions 4 --turns 4 --idle-s 2 --idle-scale 0.25 --out <json>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

SCHEMA = "personal-agent-fixture.v1"
# Token-ID ranges must stay inside the model vocabulary (~152k for Qwen3.8):
# the server rejects out-of-range prompts with HTTP 400. Shared prefix first,
# then per-session turn blocks; each turn block is TURN_STRIDE IDs wide.
PREFIX_BASE = 1000
SESSION_BASE = 10000
TURN_STRIDE = 256


def build_fixture(sessions: int, turns: int, prefix_tokens: int,
                  turn_tokens: int, idle_s: float) -> dict:
    """Deterministic fixture: sessions share one prefix (same owner), each
    turn appends `turn_tokens` new tokens, and every turn after the first
    waits `idle_s` seconds (before scaling)."""
    rows = []
    for s in range(sessions):
        turn_rows = []
        for t in range(turns):
            turn_rows.append({
                "index": t,
                "new_tokens": turn_tokens,
                "token_start": SESSION_BASE + (s * turns + t) * TURN_STRIDE,
                "idle_s_before": 0.0 if t == 0 else idle_s,
            })
        rows.append({"id": f"session-{s}", "turns": turn_rows})
    return {
        "schema": SCHEMA,
        "shared_prefix": {"tokens": prefix_tokens,
                          "token_start": PREFIX_BASE},
        "sessions": rows,
    }


def interleaved(fixture: dict) -> list[tuple[str, dict]]:
    """Global order: round-robin over sessions by turn index, so idle gaps
    of one session overlap other sessions' work."""
    order = []
    depth = max(len(s["turns"]) for s in fixture["sessions"])
    for t in range(depth):
        for s in fixture["sessions"]:
            if t < len(s["turns"]):
                order.append((s["id"], s["turns"][t]))
    return order


def session_tokens(fixture: dict, session_index: int, turn_index: int) -> list[int]:
    """Prompt for one turn: shared prefix, then this session's history up to
    and including the turn. Append-only, so turn k+1 extends turn k."""
    prefix = fixture["shared_prefix"]
    tokens = bench.range_prompt_tokens(prefix["token_start"], prefix["tokens"])
    for t in range(turn_index + 1):
        row = fixture["sessions"][session_index]["turns"][t]
        tokens += bench.range_prompt_tokens(row["token_start"], row["new_tokens"])
    return tokens


def post_generate(port: int, tokens: list[int], timeout_s: float) -> float:
    """One /generate turn. bench.http_json raises on a non-200 reply and
    returns (wall seconds, parsed body)."""
    body = bench.generate_body(bench.token_csv(tokens), 1, 1,
                               eos=-1, temperature=0.0).encode()
    seconds, _ = bench.http_json(f"http://127.0.0.1:{port}/generate",
                                 timeout_s, body)
    return seconds


def replay(port: int, fixture: dict, idle_scale: float,
           timeout_s: float) -> dict:
    index_of = {s["id"]: i for i, s in enumerate(fixture["sessions"])}
    stats_before = bench.http_json(f"http://127.0.0.1:{port}/stats",
                                   5.0)[1]
    turns = []
    for session_id, row in interleaved(fixture):
        if row["idle_s_before"] > 0:
            time.sleep(row["idle_s_before"] * idle_scale)
        tokens = session_tokens(fixture, index_of[session_id], row["index"])
        seconds = post_generate(port, tokens, timeout_s)
        turns.append({"session": session_id, "turn": row["index"],
                      "prompt_tokens": len(tokens), "seconds": seconds})
    stats_after = bench.http_json(f"http://127.0.0.1:{port}/stats",
                                  5.0)[1]
    return {"turns": turns, "stats_before": stats_before,
            "stats_after": stats_after}


def config_requires_cache(path: Path) -> bool:
    """Server startup flags that refuse a cache-disabled variant."""
    config = json.loads(path.read_text())
    return (config.get("kv_tier") == "host_offload" or
            config.get("prefix_checkpoint_tokens", 0) != 0)


def run_variant(args, fixture: dict, cache_tokens: int) -> dict:
    port = args.port
    command = [str(args.server), "--model", str(args.model),
               "--backend", args.backend, "--port", str(port),
               "--prefill-chunk", str(args.prefill_chunk),
               "--prefill-cache-tokens", str(cache_tokens)]
    config_text = None
    if args.kv_cache_config is not None and (
            cache_tokens > 0 or not config_requires_cache(args.kv_cache_config)):
        command += bench.kv_cache_config_command_args(args.kv_cache_config)
        config_text = bench.kv_cache_config_text(args.kv_cache_config)
    hardware = bench.hardware_info()
    bench.check_gpu_idle(hardware)
    process, log_path = bench.start_server(command, port,
                                           args.startup_timeout_s,
                                           "session-replay-")
    try:
        result = replay(port, fixture, args.idle_scale, args.request_timeout_s)
    finally:
        bench.stop_server(process)
    result["cache_tokens"] = cache_tokens
    result["kv_cache_config"] = config_text
    result["server_log"] = str(log_path)
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--backend", default="cuda", choices=["cuda"])
    p.add_argument("--port", type=int, default=18080)
    p.add_argument("--prefill-chunk", type=int, default=512)
    p.add_argument("--sessions", type=int, default=4)
    p.add_argument("--turns", type=int, default=4)
    p.add_argument("--prefix-tokens", type=int, default=512)
    p.add_argument("--turn-tokens", type=int, default=128)
    p.add_argument("--idle-s", type=float, default=2.0)
    p.add_argument("--idle-scale", type=float, default=1.0)
    p.add_argument("--cache-tokens", type=int, default=32768)
    bench.add_kv_cache_config_argument(
        p, "kv-cache-config.v1 JSON passed to both variants, except cache-only "
           "switches (host_offload / prefix_checkpoint_tokens) skip the "
           "cache-off variant; its text is recorded in the readout")
    p.add_argument("--startup-timeout-s", type=float, default=900)
    p.add_argument("--request-timeout-s", type=float, default=300)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    fixture = build_fixture(args.sessions, args.turns, args.prefix_tokens,
                            args.turn_tokens, args.idle_s)
    payload = {"schema": "session-replay.v1", "fixture": fixture,
               "args": {k: str(v) for k, v in vars(args).items()
                        if k != "out"},
               "variants": []}
    for cache_tokens in (0, args.cache_tokens):
        payload["variants"].append(run_variant(args, fixture, cache_tokens))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"readout: {args.out}")
    for v in payload["variants"]:
        secs = [t["seconds"] for t in v["turns"]]
        print(f"cache={v['cache_tokens']} turns={len(secs)} "
              f"mean={sum(secs) / len(secs):.3f}s max={max(secs):.3f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
