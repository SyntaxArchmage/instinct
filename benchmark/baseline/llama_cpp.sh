#!/usr/bin/env bash
# Baseline benchmark: llama.cpp. Usage: benchmark/baseline/llama_cpp.sh <model.gguf>
# Env: LLAMA_BENCH, LLAMA_REPO, REPS=5, OUT_DIR, NGL=999, FA=on, KV=f16, MODEL_SHA256
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
MODEL=${1:?usage: llama_cpp.sh <model.gguf>}
LLAMA_BENCH=${LLAMA_BENCH:-$ROOT/third_party/llama.cpp/build/bin/llama-bench}
LLAMA_REPO=${LLAMA_REPO:-$ROOT/third_party/llama.cpp}
REPS=${REPS:-5}
OUT_DIR=${OUT_DIR:-$ROOT/benchmark/results}
NGL=${NGL:-999}
FA=${FA:-on}
KV=${KV:-f16}

[ -x "$LLAMA_BENCH" ] || { echo "llama-bench not found: $LLAMA_BENCH" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "model not found: $MODEL" >&2; exit 1; }

mkdir -p "$OUT_DIR"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
NAME=$(basename "$MODEL" .gguf)
PREFIX="$OUT_DIR/llama_cpp_${NAME}_${STAMP}"

COMMIT=unknown
[ -d "$LLAMA_REPO/.git" ] && COMMIT=$(git -C "$LLAMA_REPO" rev-parse HEAD)

SHA=${MODEL_SHA256:-$(sha256sum "$MODEL" | cut -d' ' -f1)}

cat > "${PREFIX}.meta.json" <<EOF
{
  "baseline": "llama.cpp",
  "model": "$MODEL",
  "model_sha256": "$SHA",
  "llama_repo": "$LLAMA_REPO",
  "llama_commit": "$COMMIT",
  "llama_bench_version": "$("$LLAMA_BENCH" --version 2>/dev/null | head -1)",
  "reps": $REPS,
  "gpu_layers": $NGL,
  "flash_attn": "$FA",
  "kv_cache": "$KV/$KV"
}
EOF

run() {
  local tag=$1; shift
  echo "== $tag" >&2
  "$LLAMA_BENCH" -m "$MODEL" -ngl "$NGL" -fa "$FA" -ctk "$KV" -ctv "$KV" \
    -r "$REPS" -o json "$@" > "${PREFIX}.${tag}.json"
}

run prefill -p 512,2048,8192 -n 0
run decode -p 0 -n 128 -d 1024,4096,32768

echo "wrote ${PREFIX}.{meta,prefill,decode}.json" >&2
