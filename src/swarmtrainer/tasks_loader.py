"""Task discovery + loading.

A task lives in a directory containing `task.yaml` (the manifest) and the
training script(s). Tasks are bundled under `swarmtrainer/tasks/<id>/`.
"""

from __future__ import annotations

import os
import shutil
import tempfile

import yaml

from swarmtrainer.schema import TaskSpec

TASKS_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tasks")


def tasks_root() -> str:
    return TASKS_ROOT


def list_task_ids() -> list[str]:
    if not os.path.isdir(TASKS_ROOT):
        return []
    return sorted(
        d for d in os.listdir(TASKS_ROOT)
        if os.path.isfile(os.path.join(TASKS_ROOT, d, "task.yaml"))
    )


def load_task(task_id: str) -> tuple[TaskSpec, str]:
    """Return (spec, task_dir). task_dir is the bundled source directory."""
    task_dir = os.path.join(TASKS_ROOT, task_id)
    manifest = os.path.join(task_dir, "task.yaml")
    if not os.path.isfile(manifest):
        raise FileNotFoundError(f"no task {task_id!r} (looked in {manifest})")
    with open(manifest) as f:
        data = yaml.safe_load(f)
    spec = TaskSpec(**data)
    return spec, task_dir


def materialize(task_id: str, dest: str | None = None) -> tuple[TaskSpec, str]:
    """Copy a task into a fresh working directory the agents can edit.

    Returns (spec, work_dir). The bundled source is never modified.
    """
    spec, task_dir = load_task(task_id)
    work_dir = dest or tempfile.mkdtemp(prefix=f"swarmtrainer-{task_id}-")
    if os.path.abspath(work_dir) != os.path.abspath(task_dir):
        for entry in os.listdir(task_dir):
            if entry == "task.yaml":
                continue
            src = os.path.join(task_dir, entry)
            dst = os.path.join(work_dir, entry)
            if os.path.isdir(src):
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)
    return spec, work_dir
