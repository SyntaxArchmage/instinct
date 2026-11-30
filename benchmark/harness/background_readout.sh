#!/usr/bin/env bash
# Foreground-vs-background readout on one fixed background trace.
#
# For each mode and repetition: start instinct-server with --serve-mode <mode>
# on a chosen GPU, wait until it answers /model, replay the same trace with
# background_trace.py, stop that server by its port, and write one summary per
# run. The trace is generated once, so every run sees identical requests. The
# table at the end comes from `background_trace.py compare`.
#
#   benchmark/harness/background_readout.sh \
#     --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
#     --server build-serve-mode/inference/instinct-server \
#     --gpu 1 --port 18080 --out var/readout/bg-n16-s1-burst \
#     --scenario bg-n16-burst --reps 3
#
# --scenario sets the workload and client concurrency; any explicit flag after
# it overrides that value. Extra server flags (e.g. --background-prefill-chunk
# 4096) go after `--`. See background-readout.md for the scenario matrix.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODEL=""; SERVER=""; GPU=1; PORT=18080; OUT=""
MODES="foreground background"; REPS=3
COUNT=16; SEED=1; ARRIVAL=burst; RATE=0; CONCURRENCY=16
MAX_CONCURRENCY=8; MAX_QUEUED=32
EXTRA=()

apply_scenario() {
  case "$1" in
    bg-n16-burst)   COUNT=16;  ARRIVAL=burst;   RATE=0;   CONCURRENCY=16;  MAX_QUEUED=32 ;;
    bg-n64-burst)   COUNT=64;  ARRIVAL=burst;   RATE=0;   CONCURRENCY=64;  MAX_QUEUED=128 ;;
    bg-n256-burst)  COUNT=256; ARRIVAL=burst;   RATE=0;   CONCURRENCY=256; MAX_QUEUED=512 ;;
    bg-n64-poisson) COUNT=64;  ARRIVAL=poisson; RATE=2.0; CONCURRENCY=64;  MAX_QUEUED=128 ;;
    *) echo "unknown scenario: $1" >&2; exit 2 ;;
  esac
}

while [ $# -gt 0 ]; do
  case "$1" in
    --scenario) apply_scenario "$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --server) SERVER="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --modes) MODES="$2"; shift 2 ;;
    --reps) REPS="$2"; shift 2 ;;
    --count) COUNT="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --arrival) ARRIVAL="$2"; shift 2 ;;
    --rate) RATE="$2"; shift 2 ;;
    --concurrency) CONCURRENCY="$2"; shift 2 ;;
    --max-concurrency) MAX_CONCURRENCY="$2"; shift 2 ;;
    --max-queued) MAX_QUEUED="$2"; shift 2 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [ -z "$MODEL" ] || [ -z "$SERVER" ] || [ -z "$OUT" ]; then
  echo "usage: --model GGUF --server BIN --out DIR [--scenario NAME] [options]" >&2
  exit 2
fi
mkdir -p "$OUT"

TRACE="$OUT/trace.json"
python3 "$HERE/background_trace.py" generate --out "$TRACE" \
  --count "$COUNT" --seed "$SEED" --arrival "$ARRIVAL" --rate "$RATE"

for rep in $(seq 1 "$REPS"); do
  for mode in $MODES; do
    tag="$mode-$rep"
    log="$OUT/server-$tag.log"
    # A run is only valid if the server it measures is the one started here:
    # refuse to start while the port still answers, and fail on a bind error.
    if curl -s -m 2 "http://127.0.0.1:$PORT/model" >/dev/null 2>&1; then
      echo "port $PORT is already serving; stop that server before $tag" >&2
      exit 1
    fi
    CUDA_VISIBLE_DEVICES="$GPU" setsid nohup "$SERVER" --model "$MODEL" \
      --backend cuda --port "$PORT" --serve-mode "$mode" \
      --max-concurrency "$MAX_CONCURRENCY" --max-queued "$MAX_QUEUED" \
      "${EXTRA[@]}" > "$log" 2>&1 < /dev/null &
    ready=0
    for _ in $(seq 1 180); do
      if grep -q "Address already in use" "$log" 2>/dev/null; then
        echo "server for $tag could not bind the port; see $log" >&2
        exit 1
      fi
      if curl -s -m 2 "http://127.0.0.1:$PORT/model" >/dev/null 2>&1; then
        ready=1; break
      fi
      sleep 2
    done
    if [ "$ready" != 1 ]; then
      echo "server for $tag never became ready; see $log" >&2
      exit 1
    fi
    python3 "$HERE/background_trace.py" replay --trace "$TRACE" \
      --server "http://127.0.0.1:$PORT" --concurrency "$CONCURRENCY" \
      --out "$OUT/run-$tag.json" > "$OUT/summary-$tag.json"
    # setsid forks, and a command-line match would also hit this script, so stop
    # the process that is actually listening on the port, then wait until the
    # port answers nothing before the next run can start.
    pid="$(ss -ltnpH "sport = :$PORT" 2>/dev/null | grep -o 'pid=[0-9]*' | head -n 1 | cut -d= -f2 || true)"
    if [ -n "$pid" ]; then
      kill "$pid" 2>/dev/null || true
    fi
    for _ in $(seq 1 60); do
      curl -s -m 1 "http://127.0.0.1:$PORT/model" >/dev/null 2>&1 || break
      sleep 1
    done
    if curl -s -m 1 "http://127.0.0.1:$PORT/model" >/dev/null 2>&1; then
      echo "port $PORT still serving after stopping $tag" >&2
      exit 1
    fi
  done
done

python3 "$HERE/background_trace.py" compare --dir "$OUT" | tee "$OUT/table.txt"
