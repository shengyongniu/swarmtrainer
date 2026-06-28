"""The recursive multi-agent graph.

`Swarm` wires the four agents (Planner, Coder, Infra, Critic) into a LangGraph
`StateGraph` that loops until the task is solved or the Budget is exhausted:

    capture_reference -> plan -> code -> run -> evaluate -> critique -> route
                                  ^                                      |
                                  +------------- recurse ----------------+

`capture_reference` runs the *unmodified* task once single-process to get a
reference run (for loss/throughput comparison) and a full-world-size baseline
Evaluation, so the report can show before/after. Each LLM agent call adds the
brain's approximate per-call cost; the Critic's credit is accumulated per
agent across the whole trajectory.
"""

from __future__ import annotations

import os
import time
from typing import Any, Callable, Optional, TypedDict

from langgraph.graph import END, StateGraph

from swarmtrainer.agents import CoderAgent, CriticAgent, InfraAgent, PlannerAgent
from swarmtrainer.backends.base import RunBackend
from swarmtrainer.brain import Brain
from swarmtrainer.graders import evaluate
from swarmtrainer.schema import (
    AgentMessage,
    AgentRole,
    Backend,
    Budget,
    Evaluation,
    Plan,
    RoundRecord,
    RunResult,
    TaskSpec,
    TrajectoryResult,
)
from swarmtrainer.tasks_loader import materialize

EventCallback = Callable[[str, dict[str, Any]], None]


class SwarmState(TypedDict, total=False):
    """Mutable state threaded through the LangGraph loop."""

    round: int
    cost_usd: float
    wall_s: float
    started_at: float

    reference: Optional[RunResult]
    baseline_eval: Optional[Evaluation]
    last_eval: Optional[Evaluation]
    best_reward: float

    history: list[str]
    rounds: list[RoundRecord]
    credit_totals: dict[str, float]

    solved: bool
    stop_reason: str

    # Per-round scratch space (plan/patch/run/eval/credit/messages for the
    # round currently in flight); flushed into `rounds` at critique time.
    _current: dict[str, Any]


class Swarm:
    """Drive the four agents recursively until solved or out of budget."""

    def __init__(
        self,
        task: TaskSpec,
        work_dir: str,
        brain: Brain,
        backend: RunBackend,
        budget: Optional[Budget] = None,
        on_event: Optional[EventCallback] = None,
    ):
        self.task = task
        self.work_dir = work_dir
        self.brain = brain
        self.backend = backend
        self.budget = budget or Budget()
        self.on_event = on_event

        self.planner = PlannerAgent(brain)
        self.coder = CoderAgent(brain)
        self.infra = InfraAgent(backend, brain)
        self.critic = CriticAgent(brain)

        self._graph = self._build_graph()

    # -- events -------------------------------------------------------------
    def _emit(self, stage: str, payload: dict[str, Any]) -> None:
        if self.on_event is not None:
            self.on_event(stage, payload)

    # -- nodes --------------------------------------------------------------
    def _capture_reference(self, state: SwarmState) -> SwarmState:
        self._emit("capture_reference", {"task_id": self.task.id})
        reference = self.infra.run(self.task, self.work_dir, reference=True)
        baseline = self.infra.run(self.task, self.work_dir, reference=False)
        baseline_eval = evaluate(self.task, baseline, reference)
        self._emit(
            "reference_captured",
            {
                "reference_loss": reference.final_loss,
                "baseline_reward": baseline_eval.reward,
                "baseline_passed": baseline_eval.passed,
            },
        )
        return {
            "round": 0,
            "cost_usd": 0.0,
            "wall_s": 0.0,
            "started_at": time.time(),
            "reference": reference,
            "baseline_eval": baseline_eval,
            "last_eval": baseline_eval,
            "best_reward": baseline_eval.reward,
            "history": [
                f"baseline reward={baseline_eval.reward:.3f} "
                f"passed={baseline_eval.passed}"
            ],
            "rounds": [],
            "credit_totals": {},
            "solved": baseline_eval.passed,
            "stop_reason": "",
            "_current": {},
        }

    def _plan(self, state: SwarmState) -> SwarmState:
        rnd = state["round"] + 1
        plan = self.planner.plan(self.task, state.get("last_eval"), state.get("history", []))
        cost = state["cost_usd"] + self.brain.approx_cost_per_call_usd
        self._emit("plan", {"round": rnd, "action": plan.action, "reasoning": plan.reasoning})
        msg = AgentMessage(
            role=AgentRole.PLANNER, round=rnd,
            content=plan.action, data=plan.model_dump(),
        )
        return {
            "round": rnd,
            "cost_usd": cost,
            "_current": {"plan": plan, "messages": [msg]},
        }

    def _code(self, state: SwarmState) -> SwarmState:
        rnd = state["round"]
        current = state["_current"]
        plan: Plan = current["plan"]
        last_eval = state.get("last_eval")
        last_failing = [
            r.name for r in (last_eval.grader_results if last_eval else []) if not r.passed
        ]
        patch = self.coder.edit(self.work_dir, plan, last_failing)
        cost = state["cost_usd"] + self.brain.approx_cost_per_call_usd
        if patch is not None:
            path = os.path.join(self.work_dir, patch.path)
            with open(path, "w") as f:
                f.write(patch.new_content)
            current["messages"].append(
                AgentMessage(role=AgentRole.CODER, round=rnd,
                             content=patch.rationale, data={"path": patch.path})
            )
            self._emit("code", {"round": rnd, "path": patch.path, "rationale": patch.rationale})
        else:
            self._emit("code", {"round": rnd, "path": None, "rationale": "no change"})
        current["patch"] = patch
        return {"cost_usd": cost, "_current": current}

    def _run(self, state: SwarmState) -> SwarmState:
        rnd = state["round"]
        current = state["_current"]
        self._emit("run", {"round": rnd, "nproc": self.task.nproc})
        run_result = self.infra.run(self.task, self.work_dir, reference=False)
        current["run_result"] = run_result
        current["messages"].append(
            AgentMessage(role=AgentRole.INFRA, round=rnd,
                         content=f"run ok={run_result.ok} rc={run_result.returncode}",
                         data={"duration_s": run_result.duration_s})
        )
        self._emit("ran", {"round": rnd, "ok": run_result.ok,
                           "final_loss": run_result.final_loss})
        return {"_current": current}

    def _evaluate(self, state: SwarmState) -> SwarmState:
        rnd = state["round"]
        current = state["_current"]
        run_result: RunResult = current["run_result"]
        evaluation = evaluate(self.task, run_result, state.get("reference"))
        current["evaluation"] = evaluation
        self._emit(
            "evaluate",
            {
                "round": rnd,
                "reward": evaluation.reward,
                "passed": evaluation.passed,
                "graders": {r.name: r.passed for r in evaluation.grader_results},
            },
        )
        return {"_current": current}

    def _critique(self, state: SwarmState) -> SwarmState:
        rnd = state["round"]
        current = state["_current"]
        evaluation: Evaluation = current["evaluation"]
        plan: Plan = current["plan"]
        run_result: RunResult = current["run_result"]

        credit = self.critic.assess(evaluation)
        cost = state["cost_usd"] + self.brain.approx_cost_per_call_usd
        # Plan + Code + Critic each made one brain call this round.
        round_cost = 3 * self.brain.approx_cost_per_call_usd
        current["messages"].append(
            AgentMessage(role=AgentRole.CRITIC, round=rnd,
                         content=credit.reason, data={"responsible": credit.responsible.value})
        )

        credit_totals = dict(state.get("credit_totals", {}))
        for agent, score in credit.scores.items():
            credit_totals[agent] = round(credit_totals.get(agent, 0.0) + score, 4)

        wall_s = time.time() - state["started_at"]
        record = RoundRecord(
            round=rnd,
            plan=plan,
            patch=current.get("patch"),
            run_result=run_result,
            evaluation=evaluation,
            credit=credit,
            messages=current["messages"],
            cost_usd=round(round_cost, 4),
            wall_s=round(wall_s - state.get("wall_s", 0.0), 3),
        )
        rounds = state.get("rounds", []) + [record]
        history = state.get("history", []) + [
            f"round {rnd}: action='{plan.action}' reward={evaluation.reward:.3f} "
            f"passed={evaluation.passed} credit->{credit.responsible.value}"
        ]
        best_reward = max(state.get("best_reward", 0.0), evaluation.reward)

        self._emit("critique", {"round": rnd, "responsible": credit.responsible.value,
                                "reason": credit.reason})

        return {
            "cost_usd": cost,
            "wall_s": wall_s,
            "last_eval": evaluation,
            "rounds": rounds,
            "history": history,
            "credit_totals": credit_totals,
            "best_reward": best_reward,
            "solved": evaluation.passed,
            "_current": {},
        }

    # -- routing ------------------------------------------------------------
    def _route(self, state: SwarmState) -> str:
        last_eval = state.get("last_eval")
        if last_eval is not None and last_eval.passed:
            return "solved"
        reason = self.budget.exhausted(
            state["round"], state["cost_usd"], state.get("wall_s", 0.0)
        )
        if reason:
            state["stop_reason"] = reason
            return "exhausted"
        return "recurse"

    def _finalize_stop_reason(self, state: SwarmState) -> str:
        if state.get("solved"):
            return "solved"
        return state.get("stop_reason") or self.budget.exhausted(
            state["round"], state["cost_usd"], state.get("wall_s", 0.0)
        ) or "stopped"

    # -- graph --------------------------------------------------------------
    def _build_graph(self):
        g = StateGraph(SwarmState)
        g.add_node("capture_reference", self._capture_reference)
        g.add_node("plan", self._plan)
        g.add_node("code", self._code)
        g.add_node("run", self._run)
        g.add_node("evaluate", self._evaluate)
        g.add_node("critique", self._critique)

        g.set_entry_point("capture_reference")
        g.add_edge("capture_reference", "plan")
        g.add_edge("plan", "code")
        g.add_edge("code", "run")
        g.add_edge("run", "evaluate")
        g.add_edge("evaluate", "critique")
        g.add_conditional_edges(
            "critique",
            self._route,
            {"recurse": "plan", "solved": END, "exhausted": END},
        )
        return g.compile()

    # -- public API ---------------------------------------------------------
    def run(self) -> TrajectoryResult:
        recursion_limit = 4 * self.budget.max_rounds + 10
        final = self._graph.invoke({}, config={"recursion_limit": recursion_limit})
        stop_reason = self._finalize_stop_reason(final)
        self._emit("done", {"solved": bool(final.get("solved")), "stop_reason": stop_reason})

        rounds = final.get("rounds", [])
        return TrajectoryResult(
            task_id=self.task.id,
            solved=bool(final.get("solved")),
            rounds_used=len(rounds),
            stop_reason=stop_reason,
            backend=Backend(self.backend.name),
            brain=self.brain.name,
            total_cost_usd=round(final.get("cost_usd", 0.0), 4),
            total_wall_s=round(final.get("wall_s", 0.0), 2),
            best_reward=round(final.get("best_reward", 0.0), 3),
            baseline_eval=final.get("baseline_eval"),
            final_eval=final.get("last_eval"),
            rounds=rounds,
            credit_totals=final.get("credit_totals", {}),
        )


def run_task(
    task_id: str,
    brain: Brain,
    backend: RunBackend,
    budget: Optional[Budget] = None,
    nproc: Optional[int] = None,
    on_event: Optional[EventCallback] = None,
) -> TrajectoryResult:
    """Materialize a task into a scratch dir and run the swarm on it."""
    spec, work_dir = materialize(task_id)
    if nproc is not None:
        spec = spec.model_copy(update={"nproc": nproc})
    swarm = Swarm(spec, work_dir, brain, backend, budget=budget, on_event=on_event)
    return swarm.run()
