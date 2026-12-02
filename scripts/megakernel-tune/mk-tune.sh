#!/bin/bash
# Deterministic harness of the megakernel tuning workflow (piano instinct-megakernel-rsi).
# The workers only call this script; they never touch the build or timing rules.
#
#   mk-tune.sh plan
#   mk-tune.sh build  <target> <source> <out_dir>
#   mk-tune.sh verify <target> <out_dir>
#   mk-tune.sh bench  <target> <out_dir>
#   mk-tune.sh profile <target> <out_dir>
#
# <target> is `croqtile` (source: one self-contained .co) or `cuda` (source: one .cu that replaces
# inference/src/kernel/cuda/megakernel.cu). A candidate is built into the shared candidate build tree
# without touching the live source; the other target's source stays the live one.
# Every command that uses the GPU holds an exclusive lock, so concurrent callers queue.
# Outputs are JSON on stdout and in <out_dir>/<command>.json; logs live next to them.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
tune=${MK_TUNE_DIR:-$repo/var/tune/megakernel}
build=$tune/build
croq_root=${CROQTILE_ROOT:-/home/albert/workspace/croqtile}
model=${INSTINCT_TEST_MODEL:-/home/albert/workspace/instinct/var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf}
# Fixed measurement plan: "batch:context" cells, timed steps, repeats. Changing it changes every
# comparison, so it lives here and not in the workers.
cells=${MK_TUNE_CELLS:-"1:128 4:128 1:4096"}
warmup=10 steps=50 repeats=3
# The int8 activation chain gives any two implementations a logit noise floor, so correctness is the
# top-1 of every row plus the worst |d| / (0.3 + 0.2|ref|) over the full logit rows. That ratio grows
# with the decode step (the unmodified croqtile megakernel reaches 1.097 at B4c128 step 22), so verify
# runs the same cells and steps as bench (one repeat) and the limit leaves ~14% above that baseline.
max_tol_ratio=${MK_TUNE_MAX_TOL_RATIO:-1.25}

die() { echo "mk-tune: $*" >&2; exit 2; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
mode_of() { case $1 in croqtile) echo megakernel-croqtile ;; cuda) echo megakernel ;; *) die "unknown target '$1'" ;; esac; }

cmd=${1:-}; shift || true
case $cmd in
  plan)
    python3 -I - "$cells" "$warmup" "$steps" "$repeats" "$max_tol_ratio" <<'PY'
import json, sys
cells, warmup, steps, repeats, tol = sys.argv[1:]
print(json.dumps({"cells": [{"batch": int(c.split(":")[0]), "context": int(c.split(":")[1])} for c in cells.split()],
                  "warmup": int(warmup), "steps": int(steps), "repeats": int(repeats),
                  "metric": {"name": "decode_ms_sum", "unit": "ms", "direction": "lower"},
                  "max_tol_ratio": float(tol)}))
PY
    ;;

  build)
    target=${1:?target}; source=${2:?source}; out=${3:?out_dir}
    mode_of "$target" >/dev/null
    [ -f "$source" ] || die "no such source: $source"
    mkdir -p "$out" "$build"
    source=$(readlink -f "$source"); out=$(readlink -f "$out")
    # The other target keeps its live source; only the tuned one is overridden.
    cuda_src=$repo/inference/src/kernel/cuda/megakernel.cu
    gen=$repo/inference/src/kernel/croqtile/generated/megakernel_croqtile.cu
    if [ "$target" = croqtile ]; then
      mkdir -p "$out/croqtile"
      MK_SOURCE=$source CROQTILE_ROOT=$croq_root \
        "$repo/inference/src/kernel/croqtile/megakernel/build_co.sh" "$out/croqtile" >"$out/build-co.log" 2>&1 \
        || { cat "$out/build-co.log"; exit 1; }
      gen=$out/croqtile/megakernel_croqtile.cu
    else
      cuda_src=$source
    fi
    {
      cmake -S "$repo" -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=90 \
        -DINSTINCT_WITH_CUDA=ON -DINSTINCT_WITH_CROQTILE=ON -DCROQTILE_ROOT="$croq_root" \
        -DINSTINCT_MEGAKERNEL_CUDA_SOURCE="$cuda_src" -DINSTINCT_MEGAKERNEL_CROQTILE_GENERATED="$gen" &&
      cmake --build "$build" --target test_cuda_megakernel_croqtile -j"${MK_TUNE_JOBS:-32}"
    } >"$out/build.log" 2>&1 || { grep -E "error|Error" -A3 "$out/build.log" | head -60; exit 1; }
    echo "{\"built\": true, \"target\": \"$target\", \"binary\": \"$build/inference/test_cuda_megakernel_croqtile\"}"
    ;;

  verify|bench)
    target=${1:?target}; out=${2:?out_dir}
    mode=$(mode_of "$target")
    mkdir -p "$out"; out=$(readlink -f "$out")
    exe=$build/inference/test_cuda_megakernel_croqtile
    [ -x "$exe" ] || die "no test binary: run build first"
    use_cells=$cells w=$warmup s=$steps r=$repeats
    [ "$cmd" = verify ] && r=1
    : >"$out/$cmd.rows"
    mkdir -p "$tune"; exec 9>"$tune/gpu.lock"; flock 9
    for cell in $use_cells; do
      b=${cell%%:*}; c=${cell##*:}
      CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} INSTINCT_TEST_MODEL=$model INSTINCT_MEGAKERNEL_PERF=1 \
      INSTINCT_MEGAKERNEL_PERF_MODES=$mode INSTINCT_MEGAKERNEL_PERF_BATCH=$b INSTINCT_MEGAKERNEL_PERF_CONTEXT=$c \
      INSTINCT_MEGAKERNEL_PERF_WARMUP=$w INSTINCT_MEGAKERNEL_PERF_STEPS=$s INSTINCT_MEGAKERNEL_PERF_REPEATS=$r \
        timeout "${MK_TUNE_TIMEOUT:-1800}" "$exe" >"$out/$cmd-b$b-c$c.log" 2>&1 \
        || { echo "{\"ok\": false, \"reason\": \"run failed or top-1 mismatch in B$b c$c\", \"log\": \"$out/$cmd-b$b-c$c.log\"}" | tee "$out/$cmd.json"; exit 1; }
      grep -E "^perf,$mode," "$out/$cmd-b$b-c$c.log" >>"$out/$cmd.rows" || true
    done
    python3 -I - "$cmd" "$mode" "$out/$cmd.rows" "$max_tol_ratio" "$use_cells" >"$out/$cmd.json" <<'PY'
import json, statistics, sys
cmd, mode, rows_path, max_tol, cells = sys.argv[1:]
# perf,mode,batch,context,repeat,step,wall_ms,max_abs,top1_matches,tol_ratio
per = {}
tol = 0.0
for line in open(rows_path):
    f = line.strip().split(",")
    key = (int(f[2]), int(f[3]))
    per.setdefault(key, {}).setdefault(int(f[4]), []).append(float(f[6]))
    tol = max(tol, float(f[9]))
if not per:
    print(json.dumps({"ok": False, "reason": "no timing rows"})); sys.exit(0)
repeats = sorted({r for v in per.values() for r in v})
# One sample per repeat: sum over cells of the median step time of that repeat.
samples = [round(sum(statistics.median(v[r]) for v in per.values()), 6) for r in repeats]
cell_ms = {f"B{b}c{c}": round(statistics.median(statistics.median(x) for x in v.values()), 4) for (b, c), v in sorted(per.items())}
ok = tol <= float(max_tol)
print(json.dumps({"ok": ok, "mode": mode, "samples": samples, "best": min(samples), "median": statistics.median(samples),
                  "cells_ms": cell_ms, "tol_ratio_max": round(tol, 4), "max_tol_ratio": float(max_tol),
                  **({} if ok else {"reason": "tolerance ratio above the limit"})}))
PY
    cat "$out/$cmd.json"
    ;;

  profile)
    # Segment timing of the single megakernel launch, plus one decode step under ncu. Quick (default) times
    # B1c128 and B1c4096 with one sweep; full adds B4c128 and four sweeps. Each instruction is its own prefix,
    # so attribution is exact. A result is cached per built binary and budget, and only when ncu succeeded.
    # MK_TUNE_PROFILE_FORCE=1 bypasses the cache.
    target=${1:?target}; out=${2:?out_dir}
    mode=$(mode_of "$target")
    mkdir -p "$out" "$tune"; out=$(readlink -f "$out")
    exe=$build/inference/test_cuda_megakernel_croqtile
    [ -x "$exe" ] || die "no test binary: run build first"
    level=${MK_TUNE_PROFILE_LEVEL:-quick}
    case $level in
      quick) cells_default="1:128 1:4096"; reps=2 ;;
      full) cells_default="1:128 4:128 1:4096"; reps=4 ;;
      *) die "unknown MK_TUNE_PROFILE_LEVEL '$level' (quick|full)" ;;
    esac
    cells=${MK_TUNE_PROFILE_CELLS:-$cells_default}
    gpu=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=uuid --format=csv,noheader)
    run_env=(CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} INSTINCT_TEST_MODEL="$model" INSTINCT_MEGAKERNEL_PERF_MODES="$mode")
    key=$(printf '%s|%s|%s|%s|%s|%s|%s' "$(sha "$exe")" "$level" "$cells" "$reps" "$mode" "$model|$gpu" "$(sha "$here/mk-tune.sh")" \
      | sha256sum | cut -d' ' -f1)
    cache=$tune/profile-cache/$key
    if [ -z "${MK_TUNE_PROFILE_FORCE:-}" ] && [ -f "$cache/profile.json" ]; then
      cp -r "$cache/." "$out/"
      python3 -I -c 'import json,sys; p=sys.argv[1]; d=json.load(open(p)); d["cached"]=True; d["key"]=sys.argv[2]; json.dump(d, open(p,"w"))' "$out/profile.json" "$key"
      cat "$out/profile.json"
      exit 0
    fi
    exec 9>"$tune/gpu.lock"; flock 9
    : >"$out/profile.rows"
    for cell in $cells; do
      b=${cell%%:*}; c=${cell##*:}
      env "${run_env[@]}" INSTINCT_MEGAKERNEL_PROFILE=1 INSTINCT_MEGAKERNEL_PERF_BATCH=$b INSTINCT_MEGAKERNEL_PERF_CONTEXT=$c \
        INSTINCT_MEGAKERNEL_PROFILE_REPS=$reps \
        timeout "${MK_TUNE_TIMEOUT:-3000}" "$exe" >"$out/profile-b$b-c$c.log" 2>&1 \
        || { echo "{\"ok\": false, \"reason\": \"segment timing failed in B$b c$c\", \"log\": \"$out/profile-b$b-c$c.log\"}" | tee "$out/profile.json"; exit 1; }
      grep -E "^(profile|program)," "$out/profile-b$b-c$c.log" | grep -v "^profile,batch" >>"$out/profile.rows"
    done
    # One decode step under ncu: one launch of the target kernel (the oracle's kernels are filtered out by name).
    ncu_status=ok
    if command -v ncu >/dev/null; then
      env "${run_env[@]}" INSTINCT_MEGAKERNEL_PERF=1 INSTINCT_MEGAKERNEL_PERF_BATCH=1 INSTINCT_MEGAKERNEL_PERF_CONTEXT=128 \
        INSTINCT_MEGAKERNEL_PERF_WARMUP=0 INSTINCT_MEGAKERNEL_PERF_STEPS=1 INSTINCT_MEGAKERNEL_PERF_REPEATS=1 \
        timeout "${MK_TUNE_TIMEOUT:-3000}" ncu --kernel-name "regex:megakernel|persistent_decode" --launch-count 1 --csv --page raw \
          --section SpeedOfLight --section Occupancy --section WarpStateStats --section LaunchStats \
          --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis \
          "$exe" >"$out/ncu.csv" 2>"$out/ncu.err" || ncu_status=failed
    else ncu_status=missing; fi
    python3 -I - "$out" "$mode" "$ncu_status" "$level" "$cells" "$reps" "$key" >"$out/profile.json" <<'PROFILE_PY'
import csv, io, json, sys
out, mode, ncu_status, level, cells_arg, reps, key = sys.argv[1:]
OPS = ["Embedding", "Norm", "Quantize", "Linear", "Conv", "Gdn", "Rope", "Cache", "Attention", "Argmax"]
programs, cells = {}, {}
for line in open(f"{out}/profile.rows"):
    f = line.strip().split(",")
    if f[0] == "program":
        programs[f"B{f[1]}c{f[2]}"] = [int(x) for x in f[3:]]
    else:
        _, b, c, n, op, ms = f
        cells.setdefault(f"B{b}c{c}", []).append((int(n), float(ms)))
result = {"ok": bool(cells), "mode": mode, "level": level, "cached": False, "key": key,
          "cells_requested": cells_arg.split(), "reps": int(reps), "cells": {}}
for cell, rows in cells.items():
    rows.sort()
    program = programs[cell]
    seg, prev_n, prev_ms = {}, 0, 0.0
    backward = 0  # prefixes that take less time than their predecessor by more than 1 ms: interference
    # Prefix n is the first n instructions, so the time prefix n adds over prefix n-1 is instruction n's.
    for n, ms in rows:
        if n != prev_n + 1:
            sys.exit(f"{cell}: prefixes must be consecutive for exact attribution (got {n} after {prev_n})")
        name = OPS[program[n - 1]]
        if ms - prev_ms < -1.0: backward += 1
        seg[name] = seg.get(name, 0.0) + (ms - prev_ms)
        prev_n, prev_ms = n, ms
    result["cells"][cell] = {"step_ms": round(prev_ms, 4), "instructions": prev_n, "backward_prefixes": backward,
        "segments": [{"name": k, "ms": round(v, 4), "share": round(max(v, 0.0) / prev_ms, 4)}
                     for k, v in sorted(seg.items(), key=lambda kv: -kv[1])]}
first = next(iter(result["cells"].values()), None)
result["segments"] = first["segments"] if first else []
# A cell is reliable only when interference moved fewer than 2% of its prefixes backwards.
result["reliable"] = all(c["backward_prefixes"] <= 0.02 * c["instructions"] for c in result["cells"].values())
ncu = {"status": ncu_status}
if ncu_status == "ok":
    metrics = {}
    text = open(f"{out}/ncu.csv").read()
    start = text.find('"ID"')
    if start >= 0:
        # Raw page: one wide row per kernel, laid out as header, units, values.
        rows = list(csv.reader(io.StringIO(text[start:])))
        if len(rows) >= 3:
            for name, value in zip(rows[0], rows[-1]):
                try: metrics[name] = float(value.replace(",", ""))
                except ValueError: pass
    keep = ("gpu__time_duration.sum", "sm__throughput.avg.pct_of_peak_sustained_elapsed",
            "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed", "sm__warps_active.avg.pct_of_peak_sustained_active",
            "smsp__issue_active.avg.pct_of_peak_sustained_active", "launch__registers_per_thread",
            "launch__grid_size", "launch__block_size", "launch__occupancy_limit_registers",
            "launch__occupancy_limit_shared_mem", "launch__shared_mem_per_block_dynamic")
    ncu["metrics"] = {k: v for k, v in metrics.items() if k in keep or "issue_stalled" in k}
    if not ncu["metrics"]:
        ncu["status"] = "failed"
if ncu["status"] != "ok":
    ncu["note"] = "see ncu.err; counters unavailable, timing segments remain valid"
result["ncu"] = ncu
print(json.dumps(result))
PROFILE_PY
    cat "$out/profile.json"
    # Cache only a complete result: a transient ncu failure must not be replayed as if it were final.
    if python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get("ok") and d["ncu"]["status"]=="ok" else 1)' "$out/profile.json"; then
      mkdir -p "$cache" && cp -r "$out/." "$cache/"
    fi
    ;;

  *) die "usage: mk-tune.sh plan | build <target> <source> <out> | verify <target> <out> | bench <target> <out> | profile <target> <out>" ;;
esac
