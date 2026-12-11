"""gpu_health.py: ready / busy / dead, with a fake /proc and a stubbed nvidia-smi."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import gpu_health as g  # noqa: E402


@pytest.fixture(autouse=True)
def fake_root(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "PROC", str(tmp_path))
    monkeypatch.setattr(g, "GAP_S", 0)
    monkeypatch.setattr(g, "compute_apps", lambda gpu: "")  # idle unless a test says otherwise


def add_proc(root: Path, pid: int, state: str, fd_target: str, comm: str = "test_cuda_x") -> None:
    d = root / str(pid)
    (d / "fd").mkdir(parents=True)
    (d / "stat").write_text(f"{pid} ({comm}) {state} 1 1 1 0 -1\n")
    (d / "cmdline").write_bytes(b"build/inference/test_cuda_linear\0--x\0")
    os.symlink(fd_target, d / "fd" / "3")


def test_ready_when_idle():
    assert g.probe("1")[0] == g.READY


def test_busy_when_the_gpu_has_a_compute_process(monkeypatch):
    monkeypatch.setattr(g, "compute_apps", lambda gpu: "12, python")
    assert g.probe("1")[0] == g.BUSY


def test_dead_when_a_d_state_process_holds_the_gpu(tmp_path):
    add_proc(tmp_path, 4242, "D", "/dev/nvidia1")
    code, message = g.probe("1")
    assert code == g.DEAD and "4242" in message


def test_d_state_is_read_past_a_comm_containing_a_paren(tmp_path):
    add_proc(tmp_path, 5, "D", "/dev/nvidiactl", comm="a b) c")
    assert g.probe("1")[0] == g.DEAD


def test_d_state_without_a_gpu_fd_or_a_gpu_fd_without_d_state_is_not_dead(tmp_path):
    add_proc(tmp_path, 1, "D", "/tmp/some-file")  # disk wait, not the GPU
    add_proc(tmp_path, 2, "S", "/dev/nvidia1")  # sleeping, not stuck
    assert g.probe("1")[0] == g.READY


def test_transient_d_state_is_not_dead(monkeypatch):
    samples = iter([{7: "x"}, {}, {}])
    monkeypatch.setattr(g, "stuck_gpu_pids", lambda: next(samples))
    assert g.persistent_stuck() == {}


def test_dead_when_nvidia_smi_hangs_or_fails(monkeypatch):
    def hang(gpu):
        raise subprocess.TimeoutExpired("nvidia-smi", 30)

    def fail(gpu):  # also what a missing GPU index does: nvidia-smi exits non-zero
        raise subprocess.CalledProcessError(6, "nvidia-smi")

    for error in (hang, fail):
        monkeypatch.setattr(g, "compute_apps", error)
        assert g.probe("1")[0] == g.DEAD
