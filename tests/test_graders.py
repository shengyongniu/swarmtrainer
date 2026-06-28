"""Unit tests for the graders on synthetic RunResults (pass + fail cases)."""

from __future__ import annotations

from swarmtrainer.graders import evaluate
from swarmtrainer.graders.base import (
    LossMatchesReferenceGrader,
    RankAwareCheckpointGrader,
    RunsCleanGrader,
    ScalingEfficiencyGrader,
    UsesDistributedSamplerGrader,
)
from swarmtrainer.schema import RunResult, TaskSpec


def _run(metrics=None, ok=True, returncode=0, nproc=2, **kw):
    return RunResult(
        ok=ok,
        returncode=returncode,
        nproc=nproc,
        duration_s=0.1,
        metrics=metrics or {},
        **kw,
    )


def test_runs_clean_pass_and_fail():
    g = RunsCleanGrader()
    task = TaskSpec(id="t", title="t", summary="t")
    assert g.grade(task, _run(ok=True)).passed
    res = g.grade(task, _run(ok=False, returncode=1, stderr="boom\ntraceback"))
    assert not res.passed
    assert res.diagnostics["returncode"] == 1


def test_shards_data_pass_and_fail():
    g = UsesDistributedSamplerGrader()
    task = TaskSpec(id="t", title="t", summary="t")
    sharded = _run({"dataset_size": 128, "samples_seen_per_rank": 64, "world_size": 2})
    assert g.grade(task, sharded).passed
    duplicated = _run({"dataset_size": 128, "samples_seen_per_rank": 128, "world_size": 2})
    assert not g.grade(task, duplicated).passed


def test_loss_matches_reference_pass_and_fail():
    g = LossMatchesReferenceGrader()
    task = TaskSpec(id="t", title="t", summary="t", reference_loss=1.0, loss_tolerance=0.1)
    assert g.grade(task, _run({"final_loss": 1.05})).passed
    assert not g.grade(task, _run({"final_loss": 2.0})).passed


def test_loss_matches_reference_prefers_reference_run():
    g = LossMatchesReferenceGrader()
    task = TaskSpec(id="t", title="t", summary="t", reference_loss=99.0, loss_tolerance=0.1)
    ref = _run({"final_loss": 1.0}, nproc=1)
    assert g.grade(task, _run({"final_loss": 1.02}), ref).passed


def test_rank_aware_checkpoint_pass_and_fail():
    g = RankAwareCheckpointGrader()
    task = TaskSpec(id="t", title="t", summary="t")
    assert g.grade(task, _run({"checkpoint_writers": 1})).passed
    assert not g.grade(task, _run({"checkpoint_writers": 2})).passed


def test_scaling_efficiency_pass_and_fail():
    g = ScalingEfficiencyGrader()
    task = TaskSpec(id="t", title="t", summary="t", target_scaling_efficiency=0.85)
    ref = _run({"throughput_samples_per_s": 100.0, "world_size": 1}, nproc=1)
    fast = _run({"throughput_samples_per_s": 190.0, "world_size": 2})
    slow = _run({"throughput_samples_per_s": 120.0, "world_size": 2})
    assert g.grade(task, fast, ref).passed
    assert not g.grade(task, slow, ref).passed


def test_evaluate_aggregates_reward():
    task = TaskSpec(id="t", title="t", summary="t", graders=["runs_clean", "shards_data"])
    good = _run({"dataset_size": 128, "samples_seen_per_rank": 64, "world_size": 2})
    ev = evaluate(task, good)
    assert ev.passed
    assert ev.reward > 0.7
    bad = _run({"dataset_size": 128, "samples_seen_per_rank": 128, "world_size": 2})
    ev_bad = evaluate(task, bad)
    assert not ev_bad.passed
    assert ev_bad.reward < ev.reward
