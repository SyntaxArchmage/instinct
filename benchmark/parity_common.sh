#!/usr/bin/env bash
# Shared preamble for the end-to-end parity workflows (compare_logits.sh,
# compare_generation.sh): pinned tool paths, BACKEND validation, and the status
# aggregation for the two concurrent dump legs.
#
#   source "$(dirname "$0")/parity_common.sh"
#   parity_init "$BACKEND"          # sets PARITY_ROOT/_BENCH_BUILD/_CLI/...
#   "$PARITY_CLI" ... & engine_pid=$!
#   "$PARITY_LLAMA_LOGITS" ... & llama_pid=$!
#   parity_wait "$engine_pid" "$llama_pid"
#
# Callers own their argument parsing, defaults, and the comparison step.

parity_init() {
    PARITY_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
    PARITY_BENCH_BUILD=${BENCH_BUILD_DIR:-$PARITY_ROOT/build-bench}
    PARITY_INFERENCE_BUILD=${INFERENCE_BUILD_DIR:-$PARITY_BENCH_BUILD}
    PARITY_BACKEND=$1
    case "$PARITY_BACKEND" in
      cpu|cuda) ;;
      *) echo "BACKEND must be cpu or cuda" >&2; exit 2 ;;
    esac
    PARITY_CLI="$PARITY_INFERENCE_BUILD/inference/instinct-cli"
    PARITY_LLAMA_LOGITS="$PARITY_BENCH_BUILD/benchmark/llama-logits"
    PARITY_COMPARE="$PARITY_BENCH_BUILD/benchmark/benchmark-tool"
    for tool in "$PARITY_CLI" "$PARITY_LLAMA_LOGITS" "$PARITY_COMPARE"; do
      [ -x "$tool" ] || {
        echo "missing tool: $tool (build with INSTINCT_WITH_BENCHMARK_E2E=ON)" >&2
        exit 2
      }
    done
    echo "backend: $PARITY_BACKEND"
    echo "llama_commit: $(git -C "$PARITY_ROOT/third_party/llama.cpp" rev-parse HEAD 2>/dev/null || echo unknown)"
}

# Waits for both legs and fails the script when either one failed.
parity_wait() {
    local engine_status=0
    local llama_status=0
    wait "$1" || engine_status=$?
    wait "$2" || llama_status=$?
    if [ "$engine_status" -ne 0 ] || [ "$llama_status" -ne 0 ]; then
        echo "dump failed (engine=$engine_status llama=$llama_status)" >&2
        exit 1
    fi
}