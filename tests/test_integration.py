"""Slow integration tests: run the full swarm on every bundled task.

These exercise the real recursive loop with the rule-based brain over the local
CPU (gloo) backend at world size 2. Each is marked slow and given a generous
timeout; they are the end-to-end guarantee that every task is solvable offline.
"""

from __future__ import annotations

import pytest

from swarmtrainer.backends import make_backend
from swarmtrainer.brain import make_brain
from swarmtrainer.graph import run_task
from swarmtrainer.schema import Budget
from swarmtrainer.tasks_loader import list_task_ids

# Tasks expected to need more than one round (final reward must beat baseline).
MULTI_ROUND = {"single_process_loop"}

ALL_TASKS = list_task_ids()


@pytest.mark.slow
@pytest.mark.timeout(300)
@pytest.mark.parametrize("task_id", ALL_TASKS)
def test_swarm_solves_task(task_id):
    result = run_task(
        task_id,
        make_brain("rule_based"),
        make_backend("local_cpu"),
        budget=Budget(max_rounds=6),
        nproc=2,
    )
    assert result.solved, f"{task_id} not solved: {result.stop_reason}"
    assert result.final_eval is not None and result.final_eval.passed

    baseline_reward = result.baseline_eval.reward if result.baseline_eval else 0.0
    final_reward = result.final_eval.reward
    if task_id in MULTI_ROUND:
        # This task needs successive fixes (sampler then DDP), so the solved
        # trajectory must improve on the unmodified baseline.
        assert final_reward > baseline_reward


def test_there_are_five_tasks():
    assert len(ALL_TASKS) == 5
