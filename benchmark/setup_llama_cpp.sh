#!/usr/bin/env bash
# Fetch and build the llama.cpp baseline used by benchmark/.
# Usage: benchmark/setup_llama_cpp.sh [git-ref]
# Env: LLAMA_SRC (default third_party/llama.cpp), CUDA=1
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
SRC=${LLAMA_SRC:-$ROOT/third_party/llama.cpp}
REF=${1:-}
CUDA=${CUDA:-1}

if [ ! -d "$SRC/.git" ]; then
  # HTTPS is the default; fall back to SSH when the network blocks it.
  URL=${LLAMA_URL:-https://github.com/ggml-org/llama.cpp}
  if ! git clone --filter=blob:none "$URL" "$SRC"; then
    rm -rf "$SRC"
    git clone --filter=blob:none git@github.com:ggml-org/llama.cpp.git "$SRC"
  fi
fi

if [ -n "$REF" ]; then
  git -C "$SRC" rev-parse --verify --quiet "$REF^{commit}" >/dev/null \
    || git -C "$SRC" fetch origin "$REF"
  git -C "$SRC" checkout --detach "$REF"
fi

CMAKE_ARGS=(
  -DCMAKE_BUILD_TYPE=Release
  -DLLAMA_BUILD_TESTS=OFF
  -DLLAMA_BUILD_EXAMPLES=OFF
  -DLLAMA_BUILD_SERVER=OFF
)
[ "$CUDA" = "1" ] && CMAKE_ARGS+=(-DGGML_CUDA=ON)

cmake -B "$SRC/build" -S "$SRC" "${CMAKE_ARGS[@]}"
cmake --build "$SRC/build" --target llama-bench -j"$(nproc 2>/dev/null || echo 4)"

echo "llama-bench: $SRC/build/bin/llama-bench"
echo "commit: $(git -C "$SRC" rev-parse HEAD)"
