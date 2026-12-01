#!/bin/bash
# Assemble mk.co.in (+ ops/*.inc) into one .co, generate CUDA with choreo, then append a
# cooperative launcher (MkArgs + megakernel_launch) derived from the kernel signature.
# choreo's own host wrapper takes the address of an rvalue in cooperative mode, so the
# repo convention applies: keep the __global__ kernel, own the launch.
# usage: build_co.sh [out_dir]   env: MK_SOURCE=<file.co> uses that single self-contained .co instead of assembling mk.co.in (the tuning harness's candidates), CROQTILE_ROOT (choreo is CROQTILE_ROOT/build-release/choreo), MK_BLOCKS (default 456 = 114 SMs x 4 resident), MK_INSTALL=1 installs into generated/, CHOREO
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# The checked-in .co is the source of truth for tuning: regenerating it from mk.co.in would drop its
# edits, so an out_dir is required (the tuning harness and run_test.sh always pass one).
[ -n "${1:-}" ] || { echo "build_co.sh: pass an out_dir; not regenerating the checked-in .co" >&2; exit 2; }
out=$1
mkdir -p "$out"
blocks=${MK_BLOCKS:-456}
CHOREO=${CHOREO:-${CROQTILE_ROOT:-/home/albert/workspace/croqtile}/build-release/choreo}
if [ -n "${MK_SOURCE:-}" ]; then
  [ "$(readlink -f "$MK_SOURCE")" = "$(readlink -f "$out/megakernel_croqtile.co")" ] || cp "$MK_SOURCE" "$out/megakernel_croqtile.co"
else
  cpp -P -undef -nostdinc -x c -DMK_BLOCKS="$blocks" -I"$here" "$here/mk.co.in" > "$out/megakernel_croqtile.co"
fi
# Run inside $out with relative names so the generated comments carry no absolute paths.
(cd "$out" && "$CHOREO" -es -t cute -arch=sm_90a megakernel_croqtile.co -o megakernel_croqtile.cu 2>choreo.log) \
  || { grep -E "error" -A3 "$out/choreo.log" | head -40; exit 1; }
python3 -I - "$out/megakernel_croqtile.cu" "$blocks" <<'PY'
import re, sys
path, blocks = sys.argv[1], sys.argv[2]
src = open(path).read()
m = re.search(r'__global__ void (__choreo_device_megakernel)\(([^)]*)\)', src)
assert m, 'kernel signature not found'
kernel, params = m.group(1), [p.strip() for p in m.group(2).split(',')]
fields = []
for p in params:
    name = re.split(r'[\s*]+', p)[-1]
    fields.append((p, name))
# The wrapper's launch line records the dynamic shared bytes; the launcher must match it.
launch = re.search(r'cudaLaunchCooperativeKernel\([^;]*?,\s*([^,]+),\s*0\)\);', src)
shmem = launch.group(1).strip() if launch else '0'
if shmem != '0':
    sys.exit('dynamic shared memory is "%s": extend build_co.sh to compute it' % shmem)
wrapper = src.find('\nvoid megakernel(')
assert wrapper > 0, 'host wrapper not found'
assert '__global__' not in src[wrapper:], 'unexpected device code after the host wrapper: extend build_co.sh'
src = src[:wrapper].rstrip() + '\n'
src = ('// Post-generation repair (build_co.sh): choreo cooperative mode takes the address of an\n'
       '// rvalue (&prog.data()) in its host wrapper, which does not compile. The wrapper is dropped\n'
       '// and replaced by megakernel_launch below. Reapply after regeneration (the script does).\n') + src
lines = ['', '// ---- appended by build_co.sh: cooperative launcher (do not edit) ----',
         'struct MkArgs {']
lines += ['    %s;' % p for p, _ in fields]
lines += ['};', 'inline cudaError_t megakernel_launch(const MkArgs& a, cudaStream_t stream = 0) {',
          '    void* args[] = {' + ', '.join('(void*)&a.%s' % n for _, n in fields) + '};',
          '    return cudaLaunchCooperativeKernel((const void*)%s, dim3(%s), dim3(128), args, 0, stream);' % (kernel, blocks),
          '}', 'constexpr int kMkBlocks = %s;' % blocks,
          '// Resident capacity of the cooperative grid: kMkBlocks must not exceed it.',
          'inline int megakernel_resident_blocks() {',
          '    int device = 0, sms = 0, per_sm = 0;',
          '    if (cudaGetDevice(&device) != cudaSuccess) return 0;',
          '    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) return 0;',
          '    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, (const void*)%s, 128, 0) != cudaSuccess) return 0;' % kernel,
          '    return sms * per_sm;',
          '}', '']
open(path, 'w').write(src + '\n'.join(lines))
PY
if [ "${MK_INSTALL:-0}" = "1" ]; then
  gen="$here/../generated/megakernel_croqtile.cu"
  sha=$(sha256sum "$out/megakernel_croqtile.co" | cut -d' ' -f1)
  { echo "// Generated artifact by CroqTile (choreo) -- do not edit."
    echo "// Source: megakernel/megakernel_croqtile.co (sha256 $sha), assembled from megakernel/mk.co.in + ops/*.inc"
    echo "// Command: MK_BLOCKS=$blocks MK_INSTALL=1 megakernel/build_co.sh   (choreo -es -t cute -arch=sm_90a)"
    cat "$out/megakernel_croqtile.cu"; } > "$gen"
  cp "$out/megakernel_croqtile.co" "$here/megakernel_croqtile.co"
  echo "installed $gen"
fi
echo "built $out/megakernel_croqtile.cu"
