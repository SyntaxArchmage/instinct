#!/usr/bin/env bash
# Foreground-vs-background readout on one fixed background trace.
#
# For each mode and repetition: start instinct-server with --serve-mode <mode>
# on a chosen GPU, wait until it answers /model, replay the same trace with
# background_trace.py, stop that server by its port, and write one summary per
# run. The trace is generated once, so every run sees identical requests.
#
#   benchmark/harness/background_readout.sh \
#     --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
#     --server build-serve-mode/inference/instinct-server \
#     --gpu 1 --port 18080 --out var/readout/bg-matrix-s1-n16 \
#     --modes "foreground background" --reps 3 \
#     --count 16 --seed 1 --arrival burst --concurrency 16 \
#     --max-concurrency 8 --max-queued 32
#
# Extra server flags (e.g. --background-prefill-chunk 4096) go after `--`.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

MODEL=""; SERVER=""; GPU=1; PORT=18080; OUT=""
MODES="foreground background"; REPS=3
COUNT=16; SEED=1; ARRIVAL=burst; RATE=0; CONCURRENCY=16
MAX_CONCURRENCY=8; MAX_QUEUED=32
EXTRA=()

while [ $# -gt 0 ]; do
  case "$1" in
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
  echo "usage: --model GGUF --server BIN --out DIR [options]" >&2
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
    CUDA_VISIBLE_DEVICES="$GPU" setsid nohup "$SERVER" --model "$MODEL" \
      --backend cuda --port "$PORT" --serve-mode "$mode" \
      --max-concurrency "$MAX_CONCURRENCY" --max-queued "$MAX_QUEUED" \
      "${EXTRA[@]}" > "$log" 2>&1 < /dev/null &
    ready=0
    for _ in $(seq 1 180); do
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
    # setsid forks, so stop the server by what is listening on the port.
    pid="$(pgrep -f -- "--port $PORT " | head -n 1 || true)"
    [ -n "$pid" ] && kill "$pid"
    sleep 3
  done
done

python3 - "$OUT" <<'PY'
import json, pathlib, statistics, sys
out = pathlib.Path(sys.argv[1])
rows = {}
for path in sorted(out.glob("summary-*.json")):
    mode = path.stem.removeprefix("summary-").rsplit("-", 1)[0]
    rows.setdefault(mode, []).append(json.loads(path.read_text()))
print(f"{'mode':<14}{'tokens/s (mean)':>18}{'range':>16}{'makespan s':>13}{'p50 s':>9}{'runs':>6}")
for mode, runs in rows.items():
    tps = [r["tokens_per_s"] for r in runs]
    print(f"{mode:<14}{statistics.mean(tps):>18.2f}"
          f"{min(tps):>9.2f}-{max(tps):<6.2f}"
          f"{statistics.mean(r['makespan_s'] for r in runs):>13.2f}"
          f"{statistics.mean(r['completion_p50_s'] for r in runs):>9.2f}"
          f"{len(runs):>6}")
PY
