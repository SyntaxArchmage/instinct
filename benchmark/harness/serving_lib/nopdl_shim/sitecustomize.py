"""Makes SGLang and vLLM see a device without Programmatic Dependent Launch."""
import builtins, sys

_import = builtins.__import__
_pending = {"sglang.kernels.jit.utils.arch", "vllm.platforms.cuda"}


def _patch(name):
    module = sys.modules.get(name)
    if name == "vllm.platforms.cuda":
        owner = getattr(module, "CudaPlatformBase", None) or getattr(module, "CudaPlatform", None)
        if owner is None:
            return
        owner.is_arch_support_pdl = classmethod(lambda cls: False)
    else:
        if not hasattr(module, "is_arch_support_pdl"):
            return  # still executing
        module.is_arch_support_pdl = lambda: False
    _pending.discard(name)
    print(f"nopdl shim: PDL off in {name}", file=sys.stderr, flush=True)


def _hook(*args, **kwargs):
    result = _import(*args, **kwargs)
    for name in [n for n in _pending if n in sys.modules]:
        _patch(name)
    return result


builtins.__import__ = _hook

# Python runs only the first sitecustomize on the path: run the one this shadows
# (the os.memfd_create shim, which vLLM needs).
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "memfd_shim", Path(__file__).resolve().parents[1] / "shims/sitecustomize.py")
_spec.loader.exec_module(importlib.util.module_from_spec(_spec))
