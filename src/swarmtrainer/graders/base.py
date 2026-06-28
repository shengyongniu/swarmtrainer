"""Graders: turn a training run into correctness / efficiency scores.

A grader inspects the candidate run (and, when relevant, a single-process
reference run captured up front) and returns a `GraderResult`. The set of
graders applied to a task is declared in the task manifest.

Correctness graders gate `Evaluation.passed`. Efficiency graders contribute a
continuous, more robust signal that the Critic can optimize even before the
task is fully correct.
"""

from __future__ import annotations

import abc
import re
from typing import Optional

from swarmtrainer.schema import Evaluation, GraderResult, RunResult, TaskSpec


class Grader(abc.ABC):
    name: str = "base"
    kind: str = "correctness"  # or "efficiency"

    @abc.abstractmethod
    def grade(
        self,
        task: TaskSpec,
        candidate: RunResult,
        reference: Optional[RunResult] = None,
    ) -> GraderResult:
        raise NotImplementedError


class RunsCleanGrader(Grader):
    """The run must complete with a zero exit code (no crash / timeout)."""

    name = "runs_clean"
    kind = "correctness"

    def grade(self, task, candidate, reference=None) -> GraderResult:
        if candidate.ok:
            return GraderResult(name=self.name, passed=True, score=1.0,
                                detail="training process exited cleanly")
        tail = (candidate.stderr or "").strip().splitlines()[-3:]
        return GraderResult(
            name=self.name, passed=False, score=0.0,
            detail=f"exit={candidate.returncode}: " + " | ".join(tail),
            diagnostics={"returncode": candidate.returncode, "stderr_tail": tail},
        )


class UsesDistributedSamplerGrader(Grader):
    """Static + behavioural check that data is sharded across ranks.

    The training scripts emit `samples_seen_per_rank`; without a
    DistributedSampler every rank iterates the full dataset, so the total
    samples seen is ~N x the dataset. We flag that duplication.
    """

    name = "shards_data"
    kind = "correctness"

    def grade(self, task, candidate, reference=None) -> GraderResult:
        m = candidate.metrics
        dataset_size = m.get("dataset_size")
        samples_per_rank = m.get("samples_seen_per_rank")
        world = m.get("world_size") or candidate.nproc
        if dataset_size is None or samples_per_rank is None:
            return GraderResult(
                name=self.name, passed=False, score=0.0,
                detail="metrics missing dataset_size/samples_seen_per_rank",
            )
        expected = dataset_size / max(1, world)
        ratio = samples_per_rank / expected if expected else float("inf")
        # ratio ~1 => properly sharded; ratio ~N (i.e. ~world) => duplicated.
        passed = ratio <= 1.5
        score = 1.0 if passed else max(0.0, 1.0 - (ratio - 1.0) / max(1, world - 1))
        return GraderResult(
            name=self.name, passed=passed, score=round(score, 3),
            detail=(f"each rank saw {samples_per_rank} samples; expected ~{expected:.0f} "
                    f"for sharded data (ratio={ratio:.2f})"),
            diagnostics={"ratio": ratio, "world_size": world, "expected_per_rank": expected},
        )


class LossMatchesReferenceGrader(Grader):
    """Distributed final loss must match the single-process reference.

    Catches broken gradient sync / all-reduce: if grads aren't averaged across
    ranks the optimisation trajectory diverges from the 1-process reference.
    """

    name = "loss_matches_reference"
    kind = "correctness"

    def grade(self, task, candidate, reference=None) -> GraderResult:
        cand_loss = candidate.final_loss
        ref_loss = task.reference_loss
        if reference is not None and reference.final_loss is not None:
            ref_loss = reference.final_loss
        if cand_loss is None:
            return GraderResult(name=self.name, passed=False, score=0.0,
                                detail="candidate emitted no final_loss")
        if ref_loss is None:
            return GraderResult(name=self.name, passed=False, score=0.0,
                                detail="no reference loss available")
        delta = abs(cand_loss - ref_loss)
        tol = task.loss_tolerance
        passed = delta <= tol
        score = max(0.0, 1.0 - delta / (tol * 3)) if not passed else 1.0
        return GraderResult(
            name=self.name, passed=passed, score=round(score, 3),
            detail=f"final_loss={cand_loss:.4f} vs reference={ref_loss:.4f} (|Δ|={delta:.4f}, tol={tol})",
            diagnostics={"candidate_loss": cand_loss, "reference_loss": ref_loss, "delta": delta},
        )


class RankAwareCheckpointGrader(Grader):
    """Exactly one rank (rank 0) should write the checkpoint."""

    name = "rank_aware_checkpoint"
    kind = "correctness"

    def grade(self, task, candidate, reference=None) -> GraderResult:
        writers = candidate.metrics.get("checkpoint_writers")
        if writers is None:
            return GraderResult(name=self.name, passed=False, score=0.0,
                                detail="metrics missing checkpoint_writers")
        passed = writers == 1
        return GraderResult(
            name=self.name, passed=passed, score=1.0 if passed else 0.0,
            detail=f"{writers} rank(s) wrote a checkpoint (expected exactly 1)",
            diagnostics={"checkpoint_writers": writers},
        )


class ScalingEfficiencyGrader(Grader):
    """Efficiency = throughput_N / (N * throughput_1). Higher is better."""

    name = "scaling_efficiency"
    kind = "efficiency"

    def grade(self, task, candidate, reference=None) -> GraderResult:
        cand_tput = candidate.throughput
        if cand_tput is None:
            return GraderResult(name=self.name, passed=False, score=0.0,
                                detail="candidate emitted no throughput")
        ref_tput = reference.throughput if reference is not None else None
        world = candidate.metrics.get("world_size") or candidate.nproc
        if ref_tput and ref_tput > 0:
            efficiency = cand_tput / (world * ref_tput)
        else:
            # No single-process reference: fall back to raw throughput, scored
            # against the task target if provided.
            efficiency = None
        target = task.target_scaling_efficiency or 0.8
        if efficiency is None:
            return GraderResult(
                name=self.name, passed=True, score=0.5,
                detail=f"throughput={cand_tput:.1f} samples/s (no reference for scaling)",
                diagnostics={"throughput": cand_tput, "world_size": world},
            )
        passed = efficiency >= target
        score = max(0.0, min(1.0, efficiency))
        return GraderResult(
            name=self.name, passed=passed, score=round(score, 3),
            detail=f"scaling efficiency={efficiency:.2f} (target {target}); "
                   f"{cand_tput:.1f} vs {world}x{ref_tput:.1f} samples/s",
            diagnostics={"efficiency": efficiency, "throughput": cand_tput,
                         "reference_throughput": ref_tput, "world_size": world},
        )
