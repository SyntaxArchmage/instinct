#!/bin/bash
# usage: run_test.sh <name> [more names...]   (tests/test_<name>.cu)
# Builds the kernel once into a scratch dir (MK_BLOCKS=4: tests only need a small cooperative grid),
# compiles each test against the generated CUDA, runs it on GPU 0 (override with CUDA_VISIBLE_DEVICES).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)
croq=${CROQTILE_ROOT:-/home/albert/workspace/croqtile}
nvcc=${NVCC:-/usr/local/cuda-13.0/bin/nvcc}
out=$(mktemp -d /tmp/mk-test-XXXX)
trap 'rm -rf "$out"' EXIT
MK_BLOCKS=${MK_BLOCKS:-4} "$root/build_co.sh" "$out" >/dev/null
rc=0
for name in "$@"; do
  "$nvcc" -std=c++17 -arch=sm_90a -O2 -D__CHOREO_TARGET_CUTE__ -D__USE_CUDA_TYPE__ -DCUTLASS_ENABLE_TENSOR_CORE_MMA=1 \
    -DMK_GENERATED="\"$out/megakernel_croqtile.cu\"" -I"$croq/runtime" -I"$croq/extern/cutlass/include" -I"$here" \
    -o "$out/test_$name" "$here/test_$name.cu" 2>"$out/nvcc_$name.log" \
    || { grep -E "error" -A2 "$out/nvcc_$name.log" | head -30; rc=1; continue; }
  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} "$out/test_$name" || rc=1
done
exit $rc
