#!/usr/bin/env bash
# Matched-protocol throughput comparison: instinct vs llama.cpp.
# Usage: benchmark/compare_throughput.sh <model.gguf>
# Env: PROMPT=128, DECODE=16, REPS=3, BACKEND=cuda|cpu, CHUNK (default PROMPT),
#      CLI, INSTINCT_BUILD_DIR, OUT_DIR, plus llama_cpp.sh env (LLAMA_BENCH,
#      NGL, FA, KV, MODEL_SHA256).
#
# The protocol (matched PROMPT/DECODE/DEPTH/REPS, engine CHUNK=PROMPT, and the
# mismatch between engine cold reps and llama-bench's warm process) is recorded
# in docs/design/09-benchmark-tool.md.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
MODEL=${1:?usage: compare_throughput.sh <model.gguf>}
PROMPT=${PROMPT:-128}
DECODE=${DECODE:-16}
REPS=${REPS:-3}
BACKEND=${BACKEND:-cuda}
CHUNK=${CHUNK:-$PROMPT}
OUT_DIR=${OUT_DIR:-$ROOT/benchmark/results}
case "$BACKEND" in
  cuda) INSTINCT_BUILD_DIR=${INSTINCT_BUILD_DIR:-$ROOT/build-cuda} ;;
  cpu) INSTINCT_BUILD_DIR=${INSTINCT_BUILD_DIR:-$ROOT/build-bench} ;;
  *) echo "BACKEND must be cpu or cuda" >&2; exit 2 ;;
esac
CLI=${CLI:-$INSTINCT_BUILD_DIR/inference/instinct-cli}
[ -x "$CLI" ] || { echo "cli not found: $CLI" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "model not found: $MODEL" >&2; exit 1; }

mkdir -p "$OUT_DIR"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
NAME=$(basename "$MODEL" .gguf)
PREFIX="$OUT_DIR/compare_${NAME}_${BACKEND}_${STAMP}"
llama_prefix="$OUT_DIR/llama_cpp_${NAME}_${STAMP}"
engine_prefix="$OUT_DIR/instinct_${NAME}_${BACKEND}_${STAMP}"
MODEL_SHA256=${MODEL_SHA256:-$(sha256sum "$MODEL" | cut -d' ' -f1)}

export OUT_DIR REPS STAMP MODEL_SHA256 CLI
PROMPTS=$PROMPT DECODE=$DECODE DEPTHS=$PROMPT \
  "$ROOT/benchmark/baseline/llama_cpp.sh" "$MODEL"
INSTINCT_BUILD_DIR=$INSTINCT_BUILD_DIR BACKEND=$BACKEND PROMPT=$PROMPT \
  DECODE=$DECODE CHUNK=$CHUNK \
  "$ROOT/benchmark/baseline/instinct.sh" "$MODEL"

json_field() {
  python3 -c 'import json, sys
value = json.load(open(sys.argv[1]))[sys.argv[2]]
print(("true" if value else "false") if isinstance(value, bool) else value)' "$1" "$2"
}
llama_avg_ts() {
  python3 -c 'import json, sys
tests = json.load(open(sys.argv[1]))
if len(tests) != 1:
    sys.exit("expected one llama-bench test in " + sys.argv[1])
print(tests[0]["avg_ts"])' "$1"
}
ratio() {
  awk -v a="$1" -v b="$2" 'BEGIN { printf "%.3f", a / b }'
}
llama_prefill=$(llama_avg_ts "${llama_prefix}.prefill.json")
llama_decode=$(llama_avg_ts "${llama_prefix}.decode.json")
engine_prefill=$(ratio "$PROMPT" "$(json_field "${engine_prefix}.json" avg_prefill_s)")
engine_decode=$(json_field "${engine_prefix}.json" avg_decode_tokens_per_s)
prefill_ratio=$(ratio "$engine_prefill" "$llama_prefill")
decode_ratio=$(ratio "$engine_decode" "$llama_decode")
engine_commit=$(json_field "${engine_prefix}.meta.json" commit)
engine_dirty=$(json_field "${engine_prefix}.meta.json" dirty)
llama_commit=$(json_field "${llama_prefix}.meta.json" llama_commit)

cat > "${PREFIX}.json" <<EOF
{
  "baseline": "compare",
  "model": "$MODEL",
  "model_sha256": "$MODEL_SHA256",
  "backend": "$BACKEND",
  "prompt_tokens": $PROMPT,
  "prefill_chunk": $CHUNK,
  "decode_steps": $DECODE,
  "decode_depth": $PROMPT,
  "reps": $REPS,
  "instinct": {
    "commit": "$engine_commit",
    "dirty": $engine_dirty,
    "prefill_tokens_per_s": $engine_prefill,
    "decode_tokens_per_s": $engine_decode,
    "result": "${engine_prefix}.json"
  },
  "llama_cpp": {
    "commit": "$llama_commit",
    "prefill_tokens_per_s": $llama_prefill,
    "decode_tokens_per_s": $llama_decode,
    "prefill_result": "${llama_prefix}.prefill.json",
    "decode_result": "${llama_prefix}.decode.json"
  },
  "ratio_instinct_over_llama": {
    "prefill": $prefill_ratio,
    "decode": $decode_ratio
  }
}
EOF

printf 'protocol: PROMPT=%s DECODE=%s DEPTH=%s REPS=%s backend=%s chunk=%s\n' \
  "$PROMPT" "$DECODE" "$PROMPT" "$REPS" "$BACKEND" "$CHUNK"
printf 'prefill t/s: instinct %10.1f | llama.cpp %10.1f | ratio %.3fx\n' \
  "$engine_prefill" "$llama_prefill" "$prefill_ratio"
printf 'decode  t/s: instinct %10.1f | llama.cpp %10.1f | ratio %.3fx\n' \
  "$engine_decode" "$llama_decode" "$decode_ratio"
echo "wrote ${PREFIX}.json" >&2
