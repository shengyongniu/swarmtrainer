"""Shared pytest fixtures / helpers for SwarmTrainer tests."""

from __future__ import annotations

from swarmtrainer.schema import Backend, RunResult, TaskSpec


def make_run_result(
    *,
    ok: bool = True,
    returncode: int = 0,
    nproc: int = 2,
    metrics: dict | None = None,
    stderr: str = "",
) -> RunResult:
    return RunResult(
        ok=ok,
        returncode=returncode,
        nproc=nproc,
        duration_s=0.01,
        stdout="",
        stderr=stderr,
        metrics=metrics or {},
        backend=Backend.LOCAL_CPU,
    )


def make_task(**kwargs) -> TaskSpec:
    base = dict(
        id="t",
        title="t",
        summary="t",
        graders=["runs_clean"],
    )
    base.update(kwargs)
    return TaskSpec(**base)
