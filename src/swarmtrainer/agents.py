"""The four specialized agents that form the swarm.

Each agent is a thin wrapper around the shared `Brain`:

  Planner -> decides the next change (reads failing graders + history)
  Coder   -> turns the plan into a concrete file edit (a Patch)
  Infra   -> runs the edited code on a backend, returns metrics
  Critic  -> evaluates, diagnoses, and assigns credit; its feedback recurses
             back into the Planner.

Agents communicate via structured JSON so the rule-based and Bedrock brains
are interchangeable.
"""

from __future__ import annotations

import json
import os
import re
from typing import Optional

from swarmtrainer import fixes
from swarmtrainer.backends.base import RunBackend
from swarmtrainer.brain import Brain
from swarmtrainer.schema import (
    AgentRole,
    CreditAssignment,
    Evaluation,
    Patch,
    Plan,
    RunRequest,
    RunResult,
    TaskSpec,
)


def _extract_json(text: str) -> dict:
    """Pull the first JSON object out of an LLM reply (handles code fences)."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start: end + 1])
        except json.JSONDecodeError:
            pass
    return {}


# --------------------------------------------------------------------------
# Planner
# --------------------------------------------------------------------------
PLANNER_SYSTEM = """You are the Planner in a multi-agent system that fixes PyTorch \
distributed (DDP) training scripts. Given the current failing checks and history, \
decide the single most impactful next change. Respond ONLY with JSON:
{"action": "...", "target_file": "...", "instructions": "...", "done": false, "reasoning": "..."}
Set done=true only if you believe all checks already pass. Keep instructions \
specific and limited to ONE change."""


class PlannerAgent:
    role = AgentRole.PLANNER

    def __init__(self, brain: Brain):
        self.brain = brain

    def plan(self, task: TaskSpec, last_eval: Optional[Evaluation], history: list[str]) -> Plan:
        failing = [r.name for r in (last_eval.grader_results if last_eval else []) if not r.passed]
        details = {r.name: r.detail for r in (last_eval.grader_results if last_eval else [])}
        ctx = {
            "agent": "planner",
            "task_id": task.id,
            "task_summary": task.summary,
            "entrypoint": task.entrypoint,
            "hints": task.hints,
            "failing_graders": failing,
            "grader_details": details,
            "history": history[-5:],
        }
        reply = self.brain.complete(PLANNER_SYSTEM, json.dumps(ctx))
        data = _extract_json(reply) or {}
        return Plan(
            action=data.get("action", "inspect failure"),
            target_file=data.get("target_file", task.entrypoint),
            instructions=data.get("instructions", ""),
            done=bool(data.get("done", False)),
            reasoning=data.get("reasoning", ""),
        )


# --------------------------------------------------------------------------
# Coder
# --------------------------------------------------------------------------
CODER_SYSTEM = """You are the Coder. You receive a plan and the FULL current contents \
of one file. Return the COMPLETE corrected file. Respond ONLY with JSON:
{"new_content": "<entire file>", "rationale": "..."}
Make the minimal change that satisfies the plan. Do not add commentary outside JSON."""


class CoderAgent:
    role = AgentRole.CODER

    def __init__(self, brain: Brain):
        self.brain = brain

    def edit(self, work_dir: str, plan: Plan, last_failing: list[str]) -> Optional[Patch]:
        target = plan.target_file
        path = os.path.join(work_dir, target)
        if not os.path.exists(path):
            return None
        with open(path, "r") as f:
            current = f.read()

        # The rule-based brain can't author full files; detect it and apply a
        # deterministic source transform keyed to the failing grader instead.
        if self.brain.name == "rule_based":
            new_content = current
            for grader in last_failing:
                new_content = fixes.apply_fix_for(grader, new_content)
            if new_content == current:
                return None
            return Patch(path=target, new_content=new_content,
                         rationale=f"baseline fix for {last_failing}")

        ctx = {
            "agent": "coder",
            "plan": plan.model_dump(),
            "file_path": target,
            "current_content": current,
        }
        reply = self.brain.complete(CODER_SYSTEM, json.dumps(ctx))
        data = _extract_json(reply)
        new_content = data.get("new_content")
        if not new_content or new_content == current:
            return None
        return Patch(path=target, new_content=new_content,
                     rationale=data.get("rationale", plan.action))


# --------------------------------------------------------------------------
# Infra
# --------------------------------------------------------------------------
class InfraAgent:
    """Launches training on a backend. No LLM needed for the core path; the
    brain is only used to summarise logs on failure (optional)."""

    role = AgentRole.INFRA

    def __init__(self, backend: RunBackend, brain: Optional[Brain] = None):
        self.backend = backend
        self.brain = brain

    def run(self, task: TaskSpec, work_dir: str, reference: bool = False) -> RunResult:
        req = RunRequest(
            task_id=task.id,
            work_dir=work_dir,
            entrypoint=task.entrypoint,
            nproc=task.nproc,
            train_args=task.train_args,
            reference=reference,
        )
        return self.backend.run(req)


# --------------------------------------------------------------------------
# Critic
# --------------------------------------------------------------------------
CRITIC_SYSTEM = """You are the Critic in a multi-agent DDP-fixing system. Given the \
evaluation of the latest run, attribute responsibility for the outcome to one agent \
(planner, coder, infra, or critic) and assign per-agent credit in [-1, 1]. Respond \
ONLY with JSON:
{"responsible": "coder", "reason": "...", "scores": {"planner": 0.0, "coder": 0.0, "infra": 0.0, "critic": 0.0}}"""


class CriticAgent:
    role = AgentRole.CRITIC

    def __init__(self, brain: Brain):
        self.brain = brain

    def assess(self, evaluation: Evaluation) -> CreditAssignment:
        failing = [r.name for r in evaluation.grader_results if not r.passed]
        ctx = {
            "agent": "critic",
            "passed": evaluation.passed,
            "reward": evaluation.reward,
            "failing_graders": failing,
            "grader_details": {r.name: r.detail for r in evaluation.grader_results},
        }
        reply = self.brain.complete(CRITIC_SYSTEM, json.dumps(ctx))
        data = _extract_json(reply) or {}
        responsible = data.get("responsible", "coder")
        try:
            responsible_role = AgentRole(responsible)
        except ValueError:
            responsible_role = AgentRole.CODER
        return CreditAssignment(
            responsible=responsible_role,
            reason=data.get("reason", ""),
            scores={k: float(v) for k, v in (data.get("scores") or {}).items()},
        )
