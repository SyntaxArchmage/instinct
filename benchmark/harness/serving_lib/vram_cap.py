#!/usr/bin/env python3
"""Run a command on a GPU that has only `--limit-mib` of memory free.

This process allocates everything above the limit on the first visible GPU and
holds it while the command runs, so any engine sees a smaller card. Only the
capacity is emulated: bandwidth and compute stay those of the real card.

    CUDA_VISIBLE_DEVICES=1 python3 -I benchmark/harness/serving_lib/vram_cap.py --limit-mib 24564 -- <command>
"""

from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys

MIB = 1 << 20


def hold(limit_mib: int) -> int:
    """Allocate until `limit_mib` MiB are free; returns the free MiB then."""
    cuda = ctypes.CDLL("libcuda.so.1")

    def call(name, *args):
        status = getattr(cuda, name)(*args)
        if status:
            raise SystemExit(f"{name} failed with CUDA error {status}")

    call("cuInit", 0)
    device, context = ctypes.c_int(), ctypes.c_void_p()
    call("cuDeviceGet", ctypes.byref(device), 0)
    call("cuDevicePrimaryCtxRetain", ctypes.byref(context), device)
    call("cuCtxSetCurrent", context)

    free, total = ctypes.c_size_t(), ctypes.c_size_t()

    def free_bytes() -> int:
        call("cuMemGetInfo_v2", ctypes.byref(free), ctypes.byref(total))
        return free.value

    if free_bytes() < limit_mib * MIB:
        raise SystemExit(f"only {free.value // MIB} MiB free, less than the {limit_mib} MiB limit")
    while (excess := free_bytes() - limit_mib * MIB) >= 2 * MIB:
        block = ctypes.c_uint64()
        call("cuMemAlloc_v2", ctypes.byref(block), ctypes.c_size_t(min(excess, 1024 * MIB)))
    return free_bytes() // MIB


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--limit-mib", type=int, required=True)
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        p.error("no command given")
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    print(f"vram_cap: {hold(args.limit_mib)} MiB left free", flush=True)
    os.environ["VRAM_CAP_MIB"] = str(args.limit_mib)
    sys.exit(subprocess.run(command).returncode)


if __name__ == "__main__":
    main()
