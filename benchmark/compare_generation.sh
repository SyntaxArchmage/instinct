#!/usr/bin/env bash
# End-to-end greedy-generation parity against llama.cpp.
# Usage: benchmark/compare_generation.sh <model.gguf> <token,ids> <n_tokens>
# Env: BENCH_BUILD_DIR (default build-bench), INFERENCE_BUILD_DIR (default same),
#      BACKEND (cpu|cuda, default cuda; cuda needs a CUDA engine build),
#      PREFILL_CHUNK (engine prefill chunk; unset = the engine's default),
#      PENALTY_LAST_N / PENALTY_REPEAT / PENALTY_FREQ / PENALTY_PRESENT
#      (unset = no penalties). Both legs use the same values, so a penalized run
#      compares the penalty implementations as well as the model state.
#      PARITY_JSON_OUT=<path> additionally writes an instinct-token-compare.v1
#      report.
#
# Both sides decode greedily from the same prompt for n_tokens (the reference
# stops at EOS), then `benchmark-tool tokens` compares the ID streams. This is
# the strongest end-to-end check available before the tokenizer lands: the
# engine has to keep its own KV/GDN state correct for n_tokens steps, and a
# single flipped argmax breaks the rest of the stream.
#
# Build the reference with -DINSTINCT_WITH_BENCHMARK_E2E=ON so llama-logits
# exists. What token equality does and does not prove lives in
# docs/design/09-benchmark-tool.md §7.
set -euo pipefail

source "$(dirname "$0")/parity_common.sh"

MODEL=${1:?usage: compare_generation.sh <model.gguf> <token,ids> <n_tokens>}
TOKENS=${2:?usage: compare_generation.sh <model.gguf> <token,ids> <n_tokens>}
GEN=${3:?usage: compare_generation.sh <model.gguf> <token,ids> <n_tokens>}
BACKEND=${BACKEND:-cuda}
CHUNK_ARGS=()
if [ -n "${PREFILL_CHUNK:-}" ]; then CHUNK_ARGS=(--prefill-chunk "$PREFILL_CHUNK"); fi
JSON_ARGS=()
if [ -n "${PARITY_JSON_OUT:-}" ]; then JSON_ARGS=(--json-out "$PARITY_JSON_OUT"); fi
# Both tools spell the four penalty flags the same way.
PENALTY_ARGS=()
if [ -n "${PENALTY_LAST_N:-}" ]; then PENALTY_ARGS+=(--penalty-last-n "$PENALTY_LAST_N"); fi
if [ -n "${PENALTY_REPEAT:-}" ]; then PENALTY_ARGS+=(--penalty-repeat "$PENALTY_REPEAT"); fi
if [ -n "${PENALTY_FREQ:-}" ]; then PENALTY_ARGS+=(--penalty-freq "$PENALTY_FREQ"); fi
if [ -n "${PENALTY_PRESENT:-}" ]; then PENALTY_ARGS+=(--penalty-present "$PENALTY_PRESENT"); fi

case "$GEN" in
  ''|*[!0-9]*|0) echo "n_tokens must be a positive integer" >&2; exit 2 ;;
esac

# Fast-fail before the two full forward passes; the tools validate again.
parity_init "$BACKEND"
[ -f "$MODEL" ] || { echo "model not found: $MODEL" >&2; exit 2; }

OURS=$(mktemp)
LLAMA=$(mktemp)
trap 'rm -f "$OURS" "$LLAMA"' EXIT

echo "model: $MODEL"
echo "tokens: $TOKENS"
echo "generate: $GEN"
echo "chunk: ${PREFILL_CHUNK:-engine default}"
echo "penalties: last_n=${PENALTY_LAST_N:-0} repeat=${PENALTY_REPEAT:-1} freq=${PENALTY_FREQ:-0} present=${PENALTY_PRESENT:-0}"

"$PARITY_CLI" --backend "$BACKEND" --model "$MODEL" --tokens "$TOKENS" \
    "${CHUNK_ARGS[@]}" "${PENALTY_ARGS[@]}" \
    --max-new-tokens "$GEN" --tokens-out "$OURS" &
cli_pid=$!
"$PARITY_LLAMA_LOGITS" --model "$MODEL" --tokens "$TOKENS" \
    "${PENALTY_ARGS[@]}" --gen-tokens "$GEN" --gen-out "$LLAMA" &
llama_pid=$!
parity_wait "$cli_pid" "$llama_pid"
"$PARITY_COMPARE" tokens "$OURS" "$LLAMA" "${JSON_ARGS[@]}"
