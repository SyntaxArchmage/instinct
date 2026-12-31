"""os.memfd_create for interpreters built against an older glibc than the host's.

vLLM's native KV offload calls it; the uv-managed CPython in its venv lacks it.
replay.py puts this directory on PYTHONPATH for vLLM only.
"""
import ctypes
import os

if not hasattr(os, "memfd_create"):
    _libc = ctypes.CDLL(None, use_errno=True)
    os.MFD_CLOEXEC = 1

    def memfd_create(name, flags=os.MFD_CLOEXEC):
        fd = _libc.memfd_create(name.encode(), flags)
        if fd < 0:
            raise OSError(ctypes.get_errno(), "memfd_create")
        return fd

    os.memfd_create = memfd_create
