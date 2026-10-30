#!/usr/bin/env bash
# End-to-end last-token logits parity against llama.cpp.
# Usage: benchmark/compare_logits.sh <model.gguf> <token,ids> [atol] [rtol]
# Env: BENCH_BUILD_DIR (default build-bench), INFERENCE_BUILD_DIR (default same),
#      BACKEND (cpu|cuda, default cpu; cuda needs a CUDA engine build),
#      PREFILL_CHUNK (engine prefill chunk; unset = the engine's default, and a
#      value >= the token count is a single forward),
#      TOPK (top-N overlap printed by compare, default 10; 0 disables),
#      TOP1_MARGIN (tolerate an argmax mismatch when the smaller margin is below
#      this value; default 0 = any mismatch fails),
#      KEEP=1 to keep dumps under benchmark/results/logits/; change the tolerance
#      with `benchmark-tool compare` on the kept files, not by rerunning this.
#      PARITY_JSON_OUT=<path> additionally writes an instinct-compare.v1 report.
#
# Build the reference with -DINSTINCT_WITH_BENCHMARK_E2E=ON so llama-logits
# exists. The default tolerance and measured baseline live in
# docs/design/09-benchmark-tool.md.
set -euo pipefail

source "$(dirname "$0")/parity_common.sh"

ROOT=$(cd "$(dirname "$0")/.." && pwd)
MODEL=${1:?usage: compare_logits.sh <model.gguf> <token,ids> [atol] [rtol]}
TOKENS=${2:?usage: compare_logits.sh <model.gguf> <token,ids> [atol] [rtol]}
ATOL=${3:-0.25}
RTOL=${4:-1e-3}
TOPK=${TOPK:-10}
TOP1_MARGIN=${TOP1_MARGIN:-0}
BACKEND=${BACKEND:-cpu}
# Leave the engine's own prefill default in charge when PREFILL_CHUNK is unset.
CHUNK_ARGS=()
if [ -n "${PREFILL_CHUNK:-}" ]; then CHUNK_ARGS=(--prefill-chunk "$PREFILL_CHUNK"); fi
JSON_ARGS=()
if [ -n "${PARITY_JSON_OUT:-}" ]; then JSON_ARGS=(--json-out "$PARITY_JSON_OUT"); fi

# Fast-fail before the full reference dump; the CLI validates the value again.
parity_init "$BACKEND"
CLI=$PARITY_CLI
LLAMA_LOGITS=$PARITY_LLAMA_LOGITS
COMPARE=$PARITY_COMPARE
[ -f "$MODEL" ] || { echo "model not found: $MODEL" >&2; exit 2; }

if [ "${KEEP:-0}" = "1" ]; then
  NAME=$(basename "$MODEL" .gguf)
  # Token lists can be longer than the filename limit, so key the dump directory
  # by a short hash plus the count.
  TOKENS_HASH=$(printf '%s' "$TOKENS" | sha256sum)
  TOKENS_HASH=${TOKENS_HASH:0:12}
  TOKENS_TRIMMED=${TOKENS//,/}
  TOKEN_COUNT=$(( ${#TOKENS} - ${#TOKENS_TRIMMED} + 1 ))
  DUMP_DIR="$ROOT/benchmark/results/logits/${NAME}_${TOKEN_COUNT}_${TOKENS_HASH}"
  mkdir -p "$DUMP_DIR"
  OURS="$DUMP_DIR/ours.${BACKEND}.f32"
  LLAMA="$DUMP_DIR/llama.f32"
else
  OURS=$(mktemp)
  LLAMA=$(mktemp)
  trap 'rm -f "$OURS" "$LLAMA"' EXIT
fi
echo "ours: $OURS"
echo "llama: $LLAMA"

echo "model: $MODEL"
echo "tokens: $TOKENS"
echo "chunk: ${PREFILL_CHUNK:-engine default}"
echo "atol=$ATOL rtol=$RTOL topk=$TOPK top1_margin=$TOP1_MARGIN"

"$CLI" --backend "$BACKEND" --model "$MODEL" --tokens "$TOKENS" \
    "${CHUNK_ARGS[@]}" --logits-out "$OURS" &
cli_pid=$!
"$LLAMA_LOGITS" --model "$MODEL" --tokens "$TOKENS" --out "$LLAMA" &
llama_pid=$!
parity_wait "$cli_pid" "$llama_pid"
"$COMPARE" compare "$OURS" "$LLAMA" --atol "$ATOL" --rtol "$RTOL" --top1 \
    --topk "$TOPK" --top1-margin "$TOP1_MARGIN" "${JSON_ARGS[@]}"
