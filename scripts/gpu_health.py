#!/usr/bin/env python3
"""GPU health probe for a Piano loop `preflight`.

Piano runs this before every loop iteration, before any agent turn, and reads
only the exit status:

  0   ready  - the GPU answers and nothing else is using it
  75  busy   - another process uses the GPU; Piano waits and probes again
  2   dead   - the GPU cannot be used and a model cannot fix it (reboot needed)

dead means either `nvidia-smi` fails/hangs, or a process holding any NVIDIA
device node (not only the watched GPU's: a wedged driver pins all of them) sat
in uninterruptible `D` state across every sample. Such a process cannot be
killed, so every later round would only re-discover it.

Exit 2 is deliberately not 75: "busy" is somebody else's job and ends by
itself; "dead" does not.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

READY, DEAD, BUSY = 0, 2, 75  # BUSY is sysexits EX_TEMPFAIL, the code Piano reads as "wait"

PROC = "/proc"  # tests point this at a fake tree
SMI_TIMEOUT_S = 30
SAMPLES = 3  # D-state samples that must all agree: a transient D during a CUDA call is normal
GAP_S = 2


def holds_nvidia_fd(pid: str) -> bool:
    return any(os.readlink(f"{PROC}/{pid}/fd/{fd}").startswith("/dev/nvidia")
               for fd in os.listdir(f"{PROC}/{pid}/fd"))


def stuck_gpu_pids() -> dict[int, str]:
    """Processes in `D` state that hold an NVIDIA device node, pid -> cmdline."""
    found: dict[int, str] = {}
    for pid in filter(str.isdigit, os.listdir(PROC)):
        try:
            with open(f"{PROC}/{pid}/stat") as f:
                # The comm field may contain spaces and ')', so split after the last ')'.
                if f.read().rsplit(")", 1)[1].split()[0] != "D" or not holds_nvidia_fd(pid):
                    continue
            with open(f"{PROC}/{pid}/cmdline", "rb") as f:
                found[int(pid)] = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
        except OSError:
            continue  # the process exited, or is not ours to read
    return found


def persistent_stuck() -> dict[int, str]:
    stuck = stuck_gpu_pids()
    for _ in range(SAMPLES - 1):
        if not stuck:
            break
        time.sleep(GAP_S)
        now = stuck_gpu_pids()
        stuck = {pid: cmd for pid, cmd in stuck.items() if pid in now}
    return stuck


def compute_apps(gpu: str) -> str:
    """Compute processes on one GPU; nvidia-smi exits non-zero when the index does not exist."""
    out = subprocess.run(["nvidia-smi", "-i", gpu, "--query-compute-apps=pid,process_name",
                          "--format=csv,noheader"],
                         capture_output=True, text=True, timeout=SMI_TIMEOUT_S, check=True)
    return out.stdout.strip()


def probe(gpu: str) -> tuple[int, str]:
    stuck = persistent_stuck()
    if stuck:
        who = ", ".join(f"{pid} ({cmd[:80]})" for pid, cmd in sorted(stuck.items()))
        return DEAD, f"dead: uninterruptible D-state process(es) hold the GPU: {who}"
    try:
        apps = compute_apps(gpu)
    except subprocess.TimeoutExpired:
        return DEAD, f"dead: nvidia-smi did not answer within {SMI_TIMEOUT_S}s"
    except (subprocess.CalledProcessError, OSError) as error:
        return DEAD, f"dead: nvidia-smi failed for gpu {gpu}: {error}"
    if apps:
        return BUSY, f"busy: gpu {gpu} in use by {len(apps.splitlines())} compute process(es)"
    return READY, f"ready: gpu {gpu} is idle"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu", default="1", help="GPU index the perf loop measures on")
    code, message = probe(p.parse_args().gpu)
    print(message)
    return code


if __name__ == "__main__":
    sys.exit(main())
