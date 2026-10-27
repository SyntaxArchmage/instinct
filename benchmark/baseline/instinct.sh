#!/usr/bin/env bash
# Engine performance baseline: prefill + decode throughput.
# Usage: benchmark/baseline/instinct.sh <model.gguf>
# Env: INSTINCT_BUILD_DIR (default build-bench), CLI, BACKEND=cpu|cuda,
#      PROMPT=128, DECODE=16, CHUNK=64, REPS=1, OUT_DIR, STAMP, MODEL_SHA256.
# Each rep is a fresh process (cold model load); increase REPS only for variance.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
MODEL=${1:?usage: instinct.sh <model.gguf>}
BUILD=${INSTINCT_BUILD_DIR:-$ROOT/build-bench}
CLI=${CLI:-$BUILD/inference/instinct-cli}
BACKEND=${BACKEND:-cpu}
PROMPT=${PROMPT:-128}
DECODE=${DECODE:-16}
CHUNK=${CHUNK:-64}
REPS=${REPS:-1}
OUT_DIR=${OUT_DIR:-$ROOT/benchmark/results}

[ -x "$CLI" ] || { echo "cli not found: $CLI" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "model not found: $MODEL" >&2; exit 1; }
case "$BACKEND" in
  cpu|cuda) ;;
  *) echo "BACKEND must be cpu or cuda" >&2; exit 2 ;;
esac
if [ "$PROMPT" -lt 1 ] || [ "$DECODE" -lt 1 ] || [ "$CHUNK" -lt 1 ] ||
   [ "$REPS" -lt 1 ]; then
  echo "PROMPT, DECODE, CHUNK, and REPS must be positive" >&2
  exit 2
fi

mkdir -p "$OUT_DIR"
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
NAME=$(basename "$MODEL" .gguf)
PREFIX="$OUT_DIR/instinct_${NAME}_${BACKEND}_${STAMP}"
TOKENS=$(seq -s, 1 "$PROMPT")
SHA=${MODEL_SHA256:-$(sha256sum "$MODEL" | cut -d' ' -f1)}
COMMIT=$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)
DIRTY=false
[ -n "$(git -C "$ROOT" status --porcelain 2>/dev/null)" ] && DIRTY=true

prefill=()
decode=()
for _ in $(seq 1 "$REPS"); do
  line=$("$CLI" --backend "$BACKEND" --model "$MODEL" --tokens "$TOKENS" \
                  --benchmark "$DECODE" --prefill-chunk "$CHUNK")
  echo "$line" >&2
  prefill+=("$(awk -F'prefill_s=' '{split($2, a, " "); print a[1]}' <<<"$line")")
  decode+=("$(awk -F'decode_tokens_per_s=' '{print $2}' <<<"$line")")
done

join() { local IFS=,; echo "[$*]"; }
avg() { printf '%s\n' "$@" | awk '{s+=$1} END {if (NR) printf "%.6f", s/NR}'; }
avg_prefill=$(avg "${prefill[@]}")
avg_decode=$(avg "${decode[@]}")

cat > "${PREFIX}.meta.json" <<EOF
{
  "baseline": "instinct",
  "backend": "$BACKEND",
  "model": "$MODEL",
  "model_sha256": "$SHA",
  "commit": "$COMMIT",
  "dirty": $DIRTY,
  "prompt_tokens": $PROMPT,
  "prefill_chunk": $CHUNK,
  "decode_steps": $DECODE,
  "reps": $REPS
}
EOF

cat > "${PREFIX}.json" <<EOF
{
  "prefill_s": $(join "${prefill[@]}"),
  "decode_tokens_per_s": $(join "${decode[@]}"),
  "avg_prefill_s": $avg_prefill,
  "avg_decode_tokens_per_s": $avg_decode
}
EOF

echo "wrote ${PREFIX}.meta.json and ${PREFIX}.json" >&2
