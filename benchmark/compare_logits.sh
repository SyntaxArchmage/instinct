#!/usr/bin/env bash
# End-to-end last-token logits parity against llama.cpp.
# Usage: benchmark/compare_logits.sh <model.gguf> <token,ids> [atol] [rtol]
# Env: BENCH_BUILD_DIR (default build-bench), INFERENCE_BUILD_DIR (default same),
#      BACKEND (cpu|cuda, default cpu; cuda needs a CUDA engine build),
#      PREFILL_CHUNK (engine prefill chunk; unset = the engine's default, and a
#      value >= the token count is a single forward),
#      KEEP=1 to keep dumps under benchmark/results/logits/; change the tolerance
#      with `benchmark-tool compare` on the kept files, not by rerunning this.
#
# Build the reference with -DINSTINCT_WITH_BENCHMARK_E2E=ON so llama-logits
# exists. The default tolerance and measured baseline live in
# docs/design/09-benchmark-tool.md.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
MODEL=${1:?usage: compare_logits.sh <model.gguf> <token,ids> [atol] [rtol]}
TOKENS=${2:?usage: compare_logits.sh <model.gguf> <token,ids> [atol] [rtol]}
ATOL=${3:-0.25}
RTOL=${4:-1e-3}
BENCH_BUILD=${BENCH_BUILD_DIR:-$ROOT/build-bench}
INFERENCE_BUILD=${INFERENCE_BUILD_DIR:-$BENCH_BUILD}
BACKEND=${BACKEND:-cpu}
# Leave the engine's own prefill default in charge when PREFILL_CHUNK is unset.
CHUNK_ARGS=()
if [ -n "${PREFILL_CHUNK:-}" ]; then CHUNK_ARGS=(--prefill-chunk "$PREFILL_CHUNK"); fi
# Fast-fail before the full reference dump; the CLI validates the value again.
case "$BACKEND" in
  cpu|cuda) ;;
  *) echo "BACKEND must be cpu or cuda" >&2; exit 2 ;;
esac

CLI="$INFERENCE_BUILD/inference/instinct-cli"
LLAMA_LOGITS="$BENCH_BUILD/benchmark/llama-logits"
COMPARE="$BENCH_BUILD/benchmark/benchmark-tool"

for tool in "$CLI" "$LLAMA_LOGITS" "$COMPARE"; do
  [ -x "$tool" ] || { echo "missing tool: $tool (build with INSTINCT_WITH_BENCHMARK_E2E=ON)" >&2; exit 2; }
done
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
echo "backend: $BACKEND chunk: ${PREFILL_CHUNK:-engine default}"
echo "llama_commit: $(git -C "$ROOT/third_party/llama.cpp" rev-parse HEAD 2>/dev/null || echo unknown)"
echo "atol=$ATOL rtol=$RTOL"

"$CLI" --backend "$BACKEND" --model "$MODEL" --tokens "$TOKENS" \
    "${CHUNK_ARGS[@]}" --logits-out "$OURS" &
cli_pid=$!
"$LLAMA_LOGITS" --model "$MODEL" --tokens "$TOKENS" --out "$LLAMA" &
llama_pid=$!
cli_status=0
llama_status=0
wait "$cli_pid" || cli_status=$?
wait "$llama_pid" || llama_status=$?
if [ "$cli_status" -ne 0 ] || [ "$llama_status" -ne 0 ]; then
  echo "dump failed (engine=$cli_status llama=$llama_status)" >&2
  exit 1
fi
"$COMPARE" compare "$OURS" "$LLAMA" --atol "$ATOL" --rtol "$RTOL" --top1
