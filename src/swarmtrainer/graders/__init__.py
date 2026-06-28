"""Grader registry + evaluator."""

from __future__ import annotations

from typing import Optional

from swarmtrainer.graders.base import (
    Grader,
    LossMatchesReferenceGrader,
    RankAwareCheckpointGrader,
    RunsCleanGrader,
    ScalingEfficiencyGrader,
    UsesDistributedSamplerGrader,
)
from swarmtrainer.schema import Evaluation, RunResult, TaskSpec

_REGISTRY: dict[str, Grader] = {
    g.name: g
    for g in [
        RunsCleanGrader(),
        UsesDistributedSamplerGrader(),
        LossMatchesReferenceGrader(),
        RankAwareCheckpointGrader(),
        ScalingEfficiencyGrader(),
    ]
}


def get_grader(name: str) -> Grader:
    if name not in _REGISTRY:
        raise KeyError(f"unknown grader {name!r}; known: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def evaluate(
    task: TaskSpec,
    candidate: RunResult,
    reference: Optional[RunResult] = None,
) -> Evaluation:
    """Run all graders declared by the task and aggregate a reward.

    Reward = mean(correctness scores) gated to a minimum until all required
    correctness graders pass, plus a fractional bonus for efficiency. This
    keeps the Critic's signal monotone: fixing correctness always raises
    reward more than tuning efficiency, but efficiency still moves the needle.
    """
    results = [get_grader(name).grade(task, candidate, reference) for name in task.graders]

    correctness = [r for r in results if get_grader(r.name).kind == "correctness"]
    efficiency = [r for r in results if get_grader(r.name).kind == "efficiency"]

    all_correct = all(r.passed for r in correctness) if correctness else candidate.ok
    correctness_score = (
        sum(r.score for r in correctness) / len(correctness) if correctness else (1.0 if candidate.ok else 0.0)
    )
    efficiency_score = (
        sum(r.score for r in efficiency) / len(efficiency) if efficiency else 0.0
    )

    # Correctness dominates (0..0.8); efficiency adds up to 0.2, but only once
    # the run is fully correct so the swarm can't "cheat" reward by going fast
    # while wrong.
    reward = 0.8 * correctness_score
    if all_correct:
        reward += 0.2 * efficiency_score

    return Evaluation(
        passed=all_correct,
        correctness_score=round(correctness_score, 3),
        efficiency_score=round(efficiency_score, 3),
        reward=round(reward, 3),
        grader_results=results,
    )
