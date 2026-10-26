#!/usr/bin/env bash
# End-to-end last-token logits parity against llama.cpp.
# Usage: benchmark/compare_logits.sh <model.gguf> <token,ids> [atol] [rtol]
# Env: BENCH_BUILD_DIR (default build-bench), INFERENCE_BUILD_DIR (default same),
#      BACKEND (cpu|cuda, default cpu; cuda needs a CUDA engine build),
#      KEEP=1 to keep dumps under benchmark/results/logits/.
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
  DUMP_DIR="$ROOT/benchmark/results/logits/${NAME}_${BACKEND}_$(echo "$TOKENS" | tr ',' '_')"
  mkdir -p "$DUMP_DIR"
  OURS="$DUMP_DIR/ours.f32"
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
echo "backend: $BACKEND"
echo "llama_commit: $(git -C "$ROOT/third_party/llama.cpp" rev-parse HEAD 2>/dev/null || echo unknown)"
echo "atol=$ATOL rtol=$RTOL"

"$CLI" --backend "$BACKEND" --model "$MODEL" --tokens "$TOKENS" --logits-out "$OURS" &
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
