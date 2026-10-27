#!/usr/bin/env bash
# End-to-end greedy-generation parity against llama.cpp.
# Usage: benchmark/compare_generation.sh <model.gguf> <token,ids> <n_tokens>
# Env: BENCH_BUILD_DIR (default build-bench), INFERENCE_BUILD_DIR (default same),
#      BACKEND (cpu|cuda, default cuda; cuda needs a CUDA engine build),
#      PREFILL_CHUNK (engine prefill chunk; unset = the engine's default).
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

"$PARITY_CLI" --backend "$BACKEND" --model "$MODEL" --tokens "$TOKENS" \
    "${CHUNK_ARGS[@]}" --max-new-tokens "$GEN" --tokens-out "$OURS" &
cli_pid=$!
"$PARITY_LLAMA_LOGITS" --model "$MODEL" --tokens "$TOKENS" \
    --gen-tokens "$GEN" --gen-out "$LLAMA" &
llama_pid=$!
parity_wait "$cli_pid" "$llama_pid"
"$PARITY_COMPARE" tokens "$OURS" "$LLAMA"