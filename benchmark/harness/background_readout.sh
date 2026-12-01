#!/usr/bin/env bash
# Foreground-vs-background readout over the background scenario matrix.
#
# Each mode starts instinct-server once on a chosen GPU, waits until it answers
# /model, then replays every scenario's fixed trace against that same server
# (one generated trace per scenario, seeded). The server is stopped by the pid
# listening on its port after the last scenario, so a full readout costs one
# model load per mode. Each scenario gets its own directory with its trace, its
# per-run summaries, and a comparison table.
#
#   benchmark/harness/background_readout.sh \
#     --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
#     --server build-serve-mode/inference/instinct-server \
#     --gpu 1 --port 18080 --out var/readout/bg-matrix-s1
#
# --scenarios defaults to all presets in background-readout.md. --max-queued is
# fixed (512) across scenarios because it is a server flag and changing it would
# need a restart. Extra server flags go after `--`.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODEL=""; SERVER=""; GPU=1; PORT=18080; OUT=""
MODES="foreground background"
SCENARIOS="bg-n16-burst bg-n64-burst bg-n256-burst bg-n64-poisson"
SEED=1; REPS=1
MAX_CONCURRENCY=8; MAX_QUEUED=512
EXTRA=()
# Publishing is the default: the run's table lands in the CSV and the README
# background block. --no-readme keeps a scratch run out of versioned files.
PUBLISH=1
CSV_PATH="benchmark/readout/background.csv"
README_PATH="README.md"

# Sets the workload for one scenario; the replay concurrency is client-side.
scenario_params() {
  case "$1" in
    bg-n16-burst)   COUNT=16;  ARRIVAL=burst;   RATE=0;   CONCURRENCY=16 ;;
    bg-n64-burst)   COUNT=64;  ARRIVAL=burst;   RATE=0;   CONCURRENCY=64 ;;
    bg-n256-burst)  COUNT=256; ARRIVAL=burst;   RATE=0;   CONCURRENCY=256 ;;
    bg-n64-poisson) COUNT=64;  ARRIVAL=poisson; RATE=2.0; CONCURRENCY=64 ;;
    *) echo "unknown scenario: $1" >&2; exit 2 ;;
  esac
}

while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --server) SERVER="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --modes) MODES="$2"; shift 2 ;;
    --scenarios) SCENARIOS="$2"; shift 2 ;;
    --reps) REPS="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --max-concurrency) MAX_CONCURRENCY="$2"; shift 2 ;;
    --max-queued) MAX_QUEUED="$2"; shift 2 ;;
    --no-readme) PUBLISH=0; shift ;;
    --csv) CSV_PATH="$2"; shift 2 ;;
    --readme) README_PATH="$2"; shift 2 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [ -z "$MODEL" ] || [ -z "$SERVER" ] || [ -z "$OUT" ]; then
  echo "usage: --model GGUF --server BIN --out DIR [options]" >&2
  exit 2
fi
mkdir -p "$OUT"

# One trace per scenario, generated before any server starts.
for scenario in $SCENARIOS; do
  scenario_params "$scenario"
  mkdir -p "$OUT/$scenario"
  python3 "$HERE/background_trace.py" generate --out "$OUT/$scenario/trace.json" \
    --count "$COUNT" --seed "$SEED" --arrival "$ARRIVAL" --rate "$RATE"
done

for mode in $MODES; do
  log="$OUT/server-$mode.log"
  # A run is only valid if the server it measures is the one started here.
  if curl -s -m 2 "http://127.0.0.1:$PORT/model" >/dev/null 2>&1; then
    echo "port $PORT is already serving; stop that server before $mode" >&2
    exit 1
  fi
  CUDA_VISIBLE_DEVICES="$GPU" setsid nohup "$SERVER" --model "$MODEL" \
    --backend cuda --port "$PORT" --serve-mode "$mode" \
    --max-concurrency "$MAX_CONCURRENCY" --max-queued "$MAX_QUEUED" \
    "${EXTRA[@]}" > "$log" 2>&1 < /dev/null &
  ready=0
  for _ in $(seq 1 180); do
    if grep -q "Address already in use" "$log" 2>/dev/null; then
      echo "server for $mode could not bind the port; see $log" >&2
      exit 1
    fi
    if curl -s -m 2 "http://127.0.0.1:$PORT/model" >/dev/null 2>&1; then
      ready=1; break
    fi
    sleep 2
  done
  if [ "$ready" != 1 ]; then
    echo "server for $mode never became ready; see $log" >&2
    exit 1
  fi

  for scenario in $SCENARIOS; do
    scenario_params "$scenario"
    for rep in $(seq 1 "$REPS"); do
      python3 "$HERE/background_trace.py" replay --trace "$OUT/$scenario/trace.json" \
        --server "http://127.0.0.1:$PORT" --concurrency "$CONCURRENCY" \
        --out "$OUT/$scenario/run-$mode-$rep.json" \
        > "$OUT/$scenario/summary-$mode-$rep.json"
    done
  done

  # setsid forks, and a command-line match would also hit this script, so stop
  # the process that is actually listening on the port.
  pid="$(ss -ltnpH "sport = :$PORT" 2>/dev/null | grep -o 'pid=[0-9]*' | head -n 1 | cut -d= -f2 || true)"
  if [ -n "$pid" ]; then
    kill "$pid" 2>/dev/null || true
  fi
  for _ in $(seq 1 60); do
    curl -s -m 1 "http://127.0.0.1:$PORT/model" >/dev/null 2>&1 || break
    sleep 1
  done
  if curl -s -m 1 "http://127.0.0.1:$PORT/model" >/dev/null 2>&1; then
    echo "port $PORT still serving after stopping $mode" >&2
    exit 1
  fi
done

for scenario in $SCENARIOS; do
  echo "== $scenario"
  python3 "$HERE/background_trace.py" compare --dir "$OUT/$scenario" \
    | tee "$OUT/$scenario/table.txt"
done

# Default publish: flatten every run into the CSV and rewrite the README
# background block. The perf block is untouched, so the two stay incremental.
if [ "$PUBLISH" = 1 ]; then
  python3 "$HERE/readout_report.py" report --root "$OUT" \
    --csv "$CSV_PATH" --readme "$README_PATH" > "$OUT/publish.out"
  echo "published: $CSV_PATH, $README_PATH"
fi
