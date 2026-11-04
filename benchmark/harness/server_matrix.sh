#!/usr/bin/env bash
# Serving-mode matrix readout: one server_bench artifact per scenario.
# Usage: benchmark/harness/server_matrix.sh <model.gguf>
# Env: SERVER (default: server_bench.py's), PYTHON, PROMPT=128, NEW_TOKENS=8,
#      REQUESTS=4, CONCURRENCY=0 (adds each concurrent scenario's burst leg),
#      MAX_CONCURRENCY (server --max-concurrency; >1 exercises interleaving),
#      CACHE_BUDGETS (default: server_bench.py --compare-cache: 0 and the
#      server's default budget; meta.json cache_budgets=null means that
#      default), OUT_DIR, STAMP.
# The speculative scenario needs /model mtp=true and runs first, so a model
# without a draft head fails after one load rather than five.
# Each artifact is self-describing; <prefix>.meta.json records the set-level
# recipe and whether it is running/complete/failed.
set -Eeuo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
MODEL=${1:?usage: server_matrix.sh <model.gguf>}
PYTHON=${PYTHON:-python3}
PROMPT=${PROMPT:-128}
NEW_TOKENS=${NEW_TOKENS:-8}
REQUESTS=${REQUESTS:-4}
CONCURRENCY=${CONCURRENCY:-0}
OUT_DIR=${OUT_DIR:-$ROOT/benchmark/results/readout}
BENCH="$ROOT/benchmark/harness/server_bench.py"

positive_int() {
  case $2 in
    ''|*[!0-9]*|0)
      echo "$1 must be a positive integer, got '$2'" >&2
      exit 2
      ;;
  esac
}
nonnegative_int() {
  case $2 in
    ''|*[!0-9]*)
      echo "$1 must be a non-negative integer, got '$2'" >&2
      exit 2
      ;;
  esac
}
positive_int PROMPT "$PROMPT"
positive_int NEW_TOKENS "$NEW_TOKENS"
positive_int REQUESTS "$REQUESTS"
nonnegative_int CONCURRENCY "$CONCURRENCY"
[ -n "${MAX_CONCURRENCY:-}" ] && positive_int MAX_CONCURRENCY "$MAX_CONCURRENCY"
if [ -n "${CACHE_BUDGETS:-}" ]; then
  case $CACHE_BUDGETS in
    *[!0-9,]*|,*|*,|*,,*)
      echo "CACHE_BUDGETS must be comma-separated non-negative integers" >&2
      exit 2
      ;;
  esac
fi

# The speculative scenario needs a draft step; server_bench.py owns that rule
# (its parser refuses max-new-tokens < 2). Fail here instead of after the
# earlier scenarios have already loaded the model.
if [ "$NEW_TOKENS" -lt 2 ]; then
  echo "NEW_TOKENS must be at least 2 (the speculative scenario needs it)" >&2
  exit 2
fi

server_args=()
[ -n "${SERVER:-}" ] && server_args+=(--server "$SERVER")
[ -n "${MAX_CONCURRENCY:-}" ] && server_args+=(--max-concurrency "$MAX_CONCURRENCY")
cache_args=()
cache_meta=null
if [ -n "${CACHE_BUDGETS:-}" ]; then
  cache_args=(--cache-budgets "$CACHE_BUDGETS")
  cache_meta="[$CACHE_BUDGETS]"
else
  cache_args=(--compare-cache)
fi
burst_args=(--concurrency "$CONCURRENCY")

mkdir -p "$OUT_DIR"
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
NAME=$(basename "$MODEL" .gguf)
PREFIX="$OUT_DIR/server_${NAME}_${STAMP}"
META="${PREFIX}.meta.json"
scenarios=()

write_meta() {
  local scenario_json="[]"
  if [ ${#scenarios[@]} -gt 0 ]; then
    scenario_json=$(printf '"%s",' "${scenarios[@]}")
    scenario_json="[${scenario_json%,}]"
  fi
  local server_json=null
  [ -n "${SERVER:-}" ] && server_json="\"$SERVER\""
  cat > "$META" <<EOF
{
  "matrix": "server",
  "status": "$1",
  "stamp": "$STAMP",
  "prefix": "$PREFIX",
  "model": "$MODEL",
  "server": $server_json,
  "scenarios": $scenario_json,
  "prompt_tokens": $PROMPT,
  "max_new_tokens": $NEW_TOKENS,
  "requests": $REQUESTS,
  "concurrency": $CONCURRENCY,
  "max_concurrency": ${MAX_CONCURRENCY:-null},
  "cache_budgets": $cache_meta
}
EOF
}
trap 'write_meta failed' ERR
trap 'write_meta failed; exit 130' INT
trap 'write_meta failed; exit 143' TERM
trap 'write_meta failed; exit 129' HUP
write_meta running

run() {
  local name=$1
  shift
  scenarios+=("$name")
  echo "== $name" >&2
  "$PYTHON" "$BENCH" --model "$MODEL" "${server_args[@]}" \
      --prompt-tokens "$PROMPT" --requests "$REQUESTS" \
      "${cache_args[@]}" --out "${PREFIX}_${name}.json" "$@"
}

# MTP runs on the serial driver, so a burst there would only price queueing.
# It runs first: a model without a draft head fails after one load.
run speculative --speculative --max-new-tokens "$NEW_TOKENS"
run generate-json --max-new-tokens "$NEW_TOKENS" "${burst_args[@]}"
run generate-stream --stream --max-new-tokens "$NEW_TOKENS" "${burst_args[@]}"
run group --n 2 --max-new-tokens "$NEW_TOKENS" "${burst_args[@]}"
run score --mode score "${burst_args[@]}"

write_meta complete
echo "artifacts: ${PREFIX}_*.json (${META})" >&2
