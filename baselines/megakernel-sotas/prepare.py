#!/usr/bin/env python3
"""One-off baseline toolchain/build preparation, separate from the RSI loop."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

from baseline import HERE, ROOT, RUNTIME, check_pin, command, digest


def runtime_env(name):
    env = dict(os.environ)
    env["PATH"] = str(RUNTIME / f"{name}-env/bin") + ":" + str(RUNTIME / "rust/bin") + ":" + env["PATH"]
    # Reuse the installed CUDA runtime libraries instead of downloading another
    # multi-GB set for CPython 3.12. The torch Python extension itself is cp312.
    library_dirs = subprocess.check_output([sys.executable, "-c",
        "import pathlib,torch; p=pathlib.Path(torch.__file__).parent; "
        "print(':'.join([str(p/'lib')]+[str(x) for x in (p.parent/'nvidia').glob('*/lib')]))"], text=True).strip()
    env["LD_LIBRARY_PATH"] = library_dirs + ":" + env.get("LD_LIBRARY_PATH", "")
    env["CUDA_HOME"] = "/usr/local/cuda-12.8" if name == "mirage" else "/usr/local/cuda-13.0"
    env["PATH"] = env["CUDA_HOME"] + "/bin:" + env["PATH"]
    env["CARGO_HOME"] = str(RUNTIME / "cargo")
    return env


def ensure_rust(log):
    if (RUNTIME / "rust/bin/cargo").exists():
        return
    # Install only the compiler, std and Cargo; the full distribution includes
    # several large components that are unnecessary for this baseline build.
    for component in ("rustc", "rust-std", "cargo"):
        name = component + "-1.85.0-x86_64-unknown-linux-gnu"
        archive = RUNTIME / (name + ".tar.xz")
        checksum = archive.with_suffix(archive.suffix + ".sha256")
        url = "https://static.rust-lang.org/dist/" + archive.name
        if not archive.exists():
            command(["curl", "--silent", "--show-error", "--fail", "--location", "--retry", "2",
                     "--output", archive, url], log)
        command(["curl", "--silent", "--show-error", "--fail", "--location", "--output", checksum,
                 url + ".sha256"], log)
        if digest(archive) != checksum.read_text().split()[0]:
            raise RuntimeError(f"Rust component checksum mismatch: {archive}")
        command(["tar", "-xJf", archive, "-C", RUNTIME], log)
        command([RUNTIME / name / "install.sh", "--prefix=" + str(RUNTIME / "rust"),
                 "--disable-ldconfig"], log)


def toolchains(log):
    command(["uv", "python", "install", "3.12", "--install-dir", RUNTIME / "python"], log)
    interpreter = next((RUNTIME / "python").glob("cpython-3.12*/bin/python3.12"), None)
    if interpreter is None:
        raise RuntimeError("CPython 3.12 installation is incomplete")
    py = RUNTIME / "cohere-env/bin/python"
    if not py.exists():
        command(["uv", "venv", "--python", interpreter, RUNTIME / "cohere-env"], log)
    command(["uv", "pip", "install", "--python", py, "cmake==3.31.10", "ninja==1.13.0", "numpy==2.2.6",
        "filelock==3.20.3", "typing-extensions==4.15.0", "sympy==1.14.0", "networkx==3.6.1",
        "jinja2==3.1.6", "fsspec==2026.2.0"], log)
    command(["uv", "pip", "install", "--python", py, "--no-deps", "torch==2.11.0",
             "--index-url", "https://download.pytorch.org/whl/cu130"], log)
    if not (RUNTIME / "mirage-env/bin/python").exists():
        command(["uv", "venv", "--python", sys.executable, "--system-site-packages", RUNTIME / "mirage-env"], log)
    command(["uv", "pip", "install", "--python", RUNTIME / "mirage-env/bin/python",
             "cmake==3.31.10", "Cython==3.1.6", "setuptools==80.9.0", "wheel==0.45.1",
             "z3-solver==4.16.0.0", "graphviz==0.21"], log)


def build(name, log):
    source = check_pin(name)
    env = runtime_env(name)
    cmake = RUNTIME / f"{name}-env/bin/cmake"
    python = RUNTIME / f"{name}-env/bin/python"
    if name == "cohere":
        command([cmake, "-S", source, "-B", RUNTIME / "cohere-build", "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc",
            f"-DPython_EXECUTABLE={python}"], log, env=env)
        command([cmake, "--build", RUNTIME / "cohere-build", "-j", "4"], log, env=env)
        return RUNTIME / "cohere-build/libmk_release.so"
    if name != "mirage":
        raise ValueError(name)
    ensure_rust(log)
    copy = RUNTIME / "mirage-build-source"
    if not copy.exists():
        shutil.copytree(source, copy, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    for dependency in ("cutlass", "json"):
        if not (source / "deps" / dependency / "include").is_dir():
            raise RuntimeError(f"incomplete Mirage dependency checkout: {dependency}")
        shutil.copytree(source / "deps" / dependency, copy / "deps" / dependency,
                        dirs_exist_ok=True, ignore=shutil.ignore_patterns(".git"))
    # Hopper-only compilation avoids building four unused GPU architectures.
    config = copy / "CMakeLists.txt"
    config.write_text(config.read_text().replace('"75;80;86;89;90"', '"90"'))
    setup = copy / "setup.py"
    if '"-DCMAKE_CUDA_COMPILER="' not in setup.read_text():
        setup.write_text(setup.read_text().replace(
            '"-DCMAKE_CXX_COMPILER=" + os.environ["CXX"],',
            '"-DCMAKE_CXX_COMPILER=" + os.environ["CXX"],\n                "-DCMAKE_CUDA_COMPILER=" + nvcc_path,'))
    for package, directory in (("abstract_subexpr", "src/search/abstract_expr/abstract_subexpr"),
                               ("formal_verifier", "src/search/verification/formal_verifier_equiv")):
        # Keep the upstream dependency graph exact, including the v4 lock.
        shutil.copy2(source / directory / "Cargo.lock", copy / directory / "Cargo.lock")
        command(["cargo", "build", "--release", "--locked", "--target-dir", copy / "build" / package],
                log, cwd=copy / directory, env=env)
    command([python, "setup.py", "build_ext", "--inplace"], log, cwd=copy, env=env)
    binary = next((copy / "python/mirage").glob("core*.so"), None)
    if binary is None:
        raise RuntimeError("Mirage build did not produce the Python extension")
    return binary


def smoke(name, log, device):
    env = runtime_env(name)
    env["CUDA_VISIBLE_DEVICES"] = device
    py = RUNTIME / f"{name}-env/bin/python"
    binary = (RUNTIME / "cohere-build/libmk_release.so" if name == "cohere" else
              RUNTIME / "mirage-build-source/python/mirage" / ("core" + sysconfig.get_config_var("EXT_SUFFIX")))
    binary_sha256 = digest(binary)
    if name == "cohere":
        source = check_pin(name)
        command([py, source / "src/tests/test_kv_bindings.py", "--lib-path",
                 RUNTIME / "cohere-build/libmk_release.so"], log, cwd=source, env=env)
        if digest(binary) != binary_sha256:
            raise RuntimeError("Cohere binary changed during validation")
        return {"status": "executed", "binary_sha256": binary_sha256, "log_sha256": digest(log),
                "scope": "native paged KV/GIL/ABI tests; no model checkpoint",
                "matched_case": False, "classification": "native-component"}
    source = RUNTIME / "mirage-build-source"
    env["PYTHONPATH"] = str(source / "python")
    env["MIRAGE_CACHE_DIR"] = str(RUNTIME / "mirage-cache")
    (RUNTIME / "mirage-cache").mkdir(exist_ok=True)
    env["TMPDIR"] = str(RUNTIME / "mirage-cache")
    snippet = """import torch,mirage as mi
torch.manual_seed(1234)
g=mi.new_kernel_graph()
x=g.new_input(dims=(8,128),dtype=mi.float16)
w=g.new_input(dims=(128,64),dtype=mi.float16)
y=g.matmul(x,w)
g.mark_output(y)
a=torch.randn(8,128,device='cuda',dtype=torch.float16)
b=torch.randn(128,64,device='cuda',dtype=torch.float16)
out=g(inputs=[a,b])[0]
torch.testing.assert_close(out,a@b,atol=0.05,rtol=0.01)
print('Mirage compiled GPU matmul and independent torch oracle passed')
"""
    command([py, "-c", snippet], log, cwd=RUNTIME, env=env)
    if digest(binary) != binary_sha256:
        raise RuntimeError("Mirage binary changed during validation")
    return {"status": "executed", "binary_sha256": binary_sha256, "log_sha256": digest(log),
            "scope": "compiled CUDA tensor graph plus independent torch oracle",
            "matched_case": False, "classification": "native-component"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["toolchains", "build", "smoke"])
    parser.add_argument("baseline", nargs="?", choices=["cohere", "mirage"])
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if args.action != "toolchains" and args.baseline is None:
        parser.error("baseline is required for build/smoke")
    RUNTIME.mkdir(parents=True, exist_ok=True)
    log = RUNTIME / f"prepare-{args.action}-{args.baseline or 'all'}.log"
    try:
        if args.action == "toolchains":
            toolchains(log)
            result = {"status": "prepared"}
        elif args.action == "build":
            binary = build(args.baseline, log)
            result = {"status": "built", "binary": str(binary), "binary_sha256": digest(binary)}
        else:
            result = smoke(args.baseline, log, args.device)
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        result = {"status": "blocked", "reason": str(error)}
    result["log"] = str(log)
    log.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 2 if result["status"] == "blocked" else 0


if __name__ == "__main__":
    raise SystemExit(main())
