"""Local CPU backend: 'fake multi-GPU' via torch.distributed gloo.

This lets the entire recursive loop, graders, and tasks be developed and CI-
tested with zero cloud setup. We launch the training script with `torchrun`
(falling back to `python -m torch.distributed.run`) using the gloo backend so
N CPU processes behave like N ranks. The same script runs unchanged on the
EC2 GPU backend with nccl.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time

from swarmtrainer.backends.base import RunBackend
from swarmtrainer.metrics import parse_metrics
from swarmtrainer.schema import Backend, RunRequest, RunResult


def _torchrun_cmd() -> list[str]:
    """Prefer the `torchrun` console script, else the module form."""
    if shutil.which("torchrun"):
        return ["torchrun"]
    return [sys.executable, "-m", "torch.distributed.run"]


def _free_port() -> int:
    """Grab an ephemeral TCP port the OS just confirmed is free.

    A fixed rendezvous port collides when reference + candidate runs fire in
    quick succession (the previous torchrun's port lingers in TIME_WAIT),
    which surfaces as a flaky EADDRINUSE crash. Binding to port 0 lets the OS
    hand us an unused port for each run.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LocalCpuBackend(RunBackend):
    """Run training as N gloo processes on the local CPU."""

    name = "local_cpu"

    def __init__(self, master_port: int | None = None, force_cpu: bool = True):
        self.master_port = master_port
        self.force_cpu = force_cpu

    def healthcheck(self) -> tuple[bool, str]:
        try:
            import torch  # noqa: F401
        except Exception as exc:  # pragma: no cover - env dependent
            return False, f"torch not importable: {exc}"
        return True, "torch present"

    def run(self, request: RunRequest) -> RunResult:
        nproc = 1 if request.reference else max(1, request.nproc)
        master_port = self.master_port or _free_port()

        cmd = _torchrun_cmd() + [
            f"--nproc_per_node={nproc}",
            "--nnodes=1",
            f"--master_port={master_port}",
            request.entrypoint,
            *request.train_args,
        ]

        env = dict(os.environ)
        # Make the swarmtrainer package importable inside the training script
        # without requiring an install in the task's runtime.
        pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        src_root = os.path.dirname(pkg_root)
        env["PYTHONPATH"] = src_root + os.pathsep + env.get("PYTHONPATH", "")
        if self.force_cpu:
            # Hide GPUs so gloo/CPU path is exercised deterministically.
            env["CUDA_VISIBLE_DEVICES"] = ""
        env.setdefault("OMP_NUM_THREADS", "1")
        env["SWARMTRAINER_BACKEND"] = "local_cpu"

        start = time.time()
        try:
            proc = subprocess.run(
                cmd,
                cwd=request.work_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=request.timeout_s,
            )
            duration = time.time() - start
            metrics = parse_metrics(proc.stdout)
            return RunResult(
                ok=proc.returncode == 0,
                returncode=proc.returncode,
                nproc=nproc,
                duration_s=duration,
                stdout=proc.stdout[-20000:],
                stderr=proc.stderr[-20000:],
                metrics=metrics,
                backend=Backend.LOCAL_CPU,
            )
        except subprocess.TimeoutExpired as exc:
            duration = time.time() - start
            out = (exc.stdout or "")
            if isinstance(out, bytes):
                out = out.decode(errors="replace")
            return RunResult(
                ok=False,
                returncode=124,
                nproc=nproc,
                duration_s=duration,
                stdout=out[-20000:],
                stderr=f"TIMEOUT after {request.timeout_s}s",
                metrics=parse_metrics(out),
                backend=Backend.LOCAL_CPU,
            )
