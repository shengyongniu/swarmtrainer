"""Core data models for SwarmTrainer.

Everything that flows between agents, backends, and graders is a typed
Pydantic model so the recursive loop stays legible and serializable (we dump
the whole trajectory to JSON for the report).
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class Backend(str, Enum):
    LOCAL_CPU = "local_cpu"
    EC2_SSM = "ec2_ssm"


class TaskSpec(BaseModel):
    """A distributed-training problem the swarm must solve.

    A task is a self-contained directory holding a (broken or slow) training
    script plus a manifest describing how to run and grade it.
    """

    id: str
    title: str
    summary: str
    # Relative path (within the task dir) to the entrypoint the agents edit.
    entrypoint: str = "train.py"
    # The file(s) the Coder agent is allowed to modify.
    editable_files: list[str] = Field(default_factory=lambda: ["train.py"])
    # torchrun world size to launch with (number of processes / "GPUs").
    nproc: int = 2
    # Extra args appended to the training command.
    train_args: list[str] = Field(default_factory=list)
    # Which graders to apply, by name (see graders/registry).
    graders: list[str] = Field(default_factory=lambda: ["runs_clean"])
    # Reference single-process final loss for correctness comparison, if known.
    reference_loss: Optional[float] = None
    # Absolute tolerance band for "loss matches the single-process reference".
    loss_tolerance: float = 0.15
    # Target scaling efficiency for efficiency tasks (throughput_N / (N * throughput_1)).
    target_scaling_efficiency: Optional[float] = None
    # Free-form hints surfaced to the Planner (NOT the solution).
    hints: list[str] = Field(default_factory=list)
    # Tags for filtering / leaderboard grouping.
    tags: list[str] = Field(default_factory=list)


class RunRequest(BaseModel):
    """A request to actually execute a training script on some backend."""

    task_id: str
    work_dir: str  # absolute path to the (possibly edited) task copy
    entrypoint: str
    nproc: int
    train_args: list[str] = Field(default_factory=list)
    # When set, run single-process to capture a reference (nproc forced to 1).
    reference: bool = False
    timeout_s: int = 600


class RunResult(BaseModel):
    """The outcome of a single training execution."""

    ok: bool
    returncode: int
    nproc: int
    duration_s: float
    stdout: str = ""
    stderr: str = ""
    # Parsed structured metrics emitted by the training script (see metrics protocol).
    metrics: dict[str, Any] = Field(default_factory=dict)
    backend: Backend = Backend.LOCAL_CPU

    @property
    def final_loss(self) -> Optional[float]:
        v = self.metrics.get("final_loss")
        return float(v) if v is not None else None

    @property
    def throughput(self) -> Optional[float]:
        v = self.metrics.get("throughput_samples_per_s")
        return float(v) if v is not None else None


class GraderResult(BaseModel):
    name: str
    passed: bool
    score: float  # 0..1, higher is better
    detail: str = ""
    # Structured signal the Critic can use to diagnose / assign credit.
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class Evaluation(BaseModel):
    """Aggregate of all graders for one run."""

    passed: bool  # all *required* correctness graders passed
    correctness_score: float = 0.0
    efficiency_score: float = 0.0
    reward: float = 0.0
    grader_results: list[GraderResult] = Field(default_factory=list)

    def grader(self, name: str) -> Optional[GraderResult]:
        for g in self.grader_results:
            if g.name == name:
                return g
        return None


class Patch(BaseModel):
    """A proposed code change from the Coder agent.

    We use whole-file replacement (small training scripts) to keep the loop
    robust; diffs are reconstructed for display in the report.
    """

    path: str  # relative to work_dir
    new_content: str
    rationale: str = ""


class AgentRole(str, Enum):
    PLANNER = "planner"
    CODER = "coder"
    INFRA = "infra"
    CRITIC = "critic"


class AgentMessage(BaseModel):
    """One utterance in the trajectory, attributed to an agent."""

    role: AgentRole
    round: int
    content: str
    data: dict[str, Any] = Field(default_factory=dict)
    ts: float = Field(default_factory=time.time)


class Plan(BaseModel):
    """The Planner's decision for the next round."""

    action: str  # short imperative, e.g. "add DistributedSampler"
    target_file: str
    instructions: str  # detailed guidance handed to the Coder
    done: bool = False  # planner believes the task is already solved
    reasoning: str = ""


class CreditAssignment(BaseModel):
    """The Critic attributes the round's outcome to a responsible agent."""

    responsible: AgentRole
    reason: str
    # Per-agent credit in [-1, 1]; negative = caused/contributed to failure.
    scores: dict[str, float] = Field(default_factory=dict)


class RoundRecord(BaseModel):
    """Everything that happened in one recursive round, for the trajectory."""

    round: int
    plan: Optional[Plan] = None
    patch: Optional[Patch] = None
    run_result: Optional[RunResult] = None
    evaluation: Optional[Evaluation] = None
    credit: Optional[CreditAssignment] = None
    messages: list[AgentMessage] = Field(default_factory=list)
    cost_usd: float = 0.0
    wall_s: float = 0.0


class Budget(BaseModel):
    max_rounds: int = 6
    max_usd: float = 5.0
    max_wall_s: float = 1800.0

    def exhausted(self, rounds: int, usd: float, wall_s: float) -> Optional[str]:
        if rounds >= self.max_rounds:
            return f"max_rounds ({self.max_rounds}) reached"
        if usd >= self.max_usd:
            return f"max_usd (${self.max_usd:.2f}) reached"
        if wall_s >= self.max_wall_s:
            return f"max_wall_s ({self.max_wall_s:.0f}s) reached"
        return None


class TrajectoryResult(BaseModel):
    """The final, serializable output of a swarmtrainer run."""

    task_id: str
    solved: bool
    rounds_used: int
    stop_reason: str
    backend: Backend
    brain: Optional[str] = None
    total_cost_usd: float = 0.0
    total_wall_s: float = 0.0
    best_reward: float = 0.0
    baseline_eval: Optional[Evaluation] = None  # eval of the unmodified task
    final_eval: Optional[Evaluation] = None
    rounds: list[RoundRecord] = Field(default_factory=list)
    # Aggregate per-agent credit across the whole trajectory.
    credit_totals: dict[str, float] = Field(default_factory=dict)
