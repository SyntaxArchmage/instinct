#!/usr/bin/env bash
# Fetch and build the llama.cpp baseline used by benchmark/.
# Usage: benchmark/setup_llama_cpp.sh [git-ref]
# Env: LLAMA_SRC (default third_party/llama.cpp), LLAMA_URL, BUILD=1, CUDA=1,
#      SERVER=0 (build llama-server for server_compare.py),
#      CUDA_ARCH (default: detected from nvidia-smi), CMAKE_CUDA_COMPILER
# The ref defaults to benchmark/llama_cpp.ref; set BUILD=0 to fetch only.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
SRC=${LLAMA_SRC:-$ROOT/third_party/llama.cpp}
REF=${1:-}
if [ -z "$REF" ] && [ -f "$SCRIPT_DIR/llama_cpp.ref" ]; then
  REF=$(tr -d '[:space:]' < "$SCRIPT_DIR/llama_cpp.ref")
fi
BUILD=${BUILD:-1}
CUDA=${CUDA:-1}
SERVER=${SERVER:-0}

if [ ! -d "$SRC/.git" ]; then
  URL=${LLAMA_URL:-https://github.com/ggml-org/llama.cpp}
  created=0
  [ -e "$SRC" ] || created=1
  if ! timeout 300 git clone --filter=blob:none "$URL" "$SRC"; then
    # Never delete a directory the script did not create, and never silently
    # switch to upstream when the caller pinned a different URL.
    if [ -n "${LLAMA_URL:-}" ] || [ "$created" = 0 ]; then
      echo "clone failed; refusing to replace $SRC" >&2
      exit 1
    fi
    rm -rf "$SRC"
    GIT_SSH_COMMAND=${GIT_SSH_COMMAND:-"ssh -o BatchMode=yes"} \
      timeout 300 git clone --filter=blob:none git@github.com:ggml-org/llama.cpp.git "$SRC"
  fi
fi

if [ -n "$REF" ]; then
  if git -C "$SRC" rev-parse --verify --quiet "$REF^{commit}" >/dev/null; then
    git -C "$SRC" checkout --detach "$REF^{commit}"
  else
    git -C "$SRC" fetch --depth 1 origin "$REF"
    git -C "$SRC" checkout --detach FETCH_HEAD
  fi
fi

if [ "$BUILD" = "0" ]; then
  echo "llama.cpp source: $SRC"
  echo "commit: $(git -C "$SRC" rev-parse HEAD)"
  exit 0
fi

CMAKE_ARGS=(
  -DCMAKE_BUILD_TYPE=Release
  -DLLAMA_BUILD_TESTS=OFF
  -DLLAMA_BUILD_EXAMPLES=OFF
  -DLLAMA_CURL=OFF
)
TARGETS=(llama-bench)
if [ "$SERVER" = "1" ]; then
  CMAKE_ARGS+=(-DLLAMA_BUILD_SERVER=ON)
  TARGETS+=(llama-server)
else
  CMAKE_ARGS+=(-DLLAMA_BUILD_SERVER=OFF)
fi
if [ "$CUDA" = "1" ]; then
  CMAKE_ARGS+=(-DGGML_CUDA=ON)
  if [ -n "${CUDA_ARCH:-}" ]; then
    CMAKE_ARGS+=(-DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH")
  elif command -v nvidia-smi >/dev/null 2>&1; then
    arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null |
      head -1 | tr -d '. ')
    [ -n "$arch" ] && CMAKE_ARGS+=(-DCMAKE_CUDA_ARCHITECTURES="$arch")
  fi
  if [ -n "${CMAKE_CUDA_COMPILER:-}" ]; then
    CMAKE_ARGS+=(-DCMAKE_CUDA_COMPILER="$CMAKE_CUDA_COMPILER"
                 -DCUDAToolkit_ROOT="$(dirname "$(dirname "$CMAKE_CUDA_COMPILER")")")
  elif ! command -v nvcc >/dev/null 2>&1; then
    for candidate in /usr/local/cuda-*/bin/nvcc; do
      [ -x "$candidate" ] || continue
      CMAKE_ARGS+=(-DCMAKE_CUDA_COMPILER="$candidate"
                   -DCUDAToolkit_ROOT="$(dirname "$(dirname "$candidate")")")
    done
  fi
else
  CMAKE_ARGS+=(-DGGML_CUDA=OFF)
fi

cmake -B "$SRC/build" -S "$SRC" "${CMAKE_ARGS[@]}"
cmake --build "$SRC/build" --target "${TARGETS[@]}" -j"$(nproc 2>/dev/null || echo 4)"

echo "llama-bench: $SRC/build/bin/llama-bench"
if [ "$SERVER" = "1" ]; then
  echo "llama-server: $SRC/build/bin/llama-server"
fi
echo "commit: $(git -C "$SRC" rev-parse HEAD)"
