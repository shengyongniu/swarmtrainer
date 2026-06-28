"""Unit tests for report rendering (no training required)."""

from __future__ import annotations

from swarmtrainer.report import leaderboard, render_markdown
from swarmtrainer.schema import (
    Backend,
    CreditAssignment,
    AgentRole,
    Evaluation,
    GraderResult,
    Plan,
    RoundRecord,
    TrajectoryResult,
)


def _result(task_id="demo", solved=True):
    baseline = Evaluation(passed=False, reward=0.4, grader_results=[
        GraderResult(name="runs_clean", passed=True, score=1.0),
        GraderResult(name="shards_data", passed=False, score=0.0),
    ])
    final = Evaluation(passed=True, reward=0.8, grader_results=[
        GraderResult(name="runs_clean", passed=True, score=1.0),
        GraderResult(name="shards_data", passed=True, score=1.0),
    ])
    rec = RoundRecord(
        round=1,
        plan=Plan(action="add sampler", target_file="train.py", instructions="..."),
        evaluation=final,
        credit=CreditAssignment(responsible=AgentRole.CODER, reason="fixed it"),
    )
    return TrajectoryResult(
        task_id=task_id,
        solved=solved,
        rounds_used=1,
        stop_reason="solved",
        backend=Backend.LOCAL_CPU,
        brain="rule_based",
        best_reward=0.8,
        baseline_eval=baseline,
        final_eval=final,
        rounds=[rec],
        credit_totals={"coder": 1.0},
    )


def test_render_markdown_contains_key_facts():
    md = render_markdown(_result())
    assert "demo" in md
    assert "SOLVED" in md
    assert "add sampler" in md
    assert "| Round |" in md


def test_leaderboard_groups_task_and_brain():
    md = leaderboard([_result("a"), _result("b")])
    assert "rule_based" in md
    assert "| a |" in md
    assert "| b |" in md
