"""The agent 'brain': an LLM abstraction with two implementations.

- `BedrockBrain` wraps Claude on AWS Bedrock (the production brain).
- `RuleBasedBrain` is a deterministic, dependency-free baseline that knows how
  to fix the bundled tasks. It exists so (a) CI and the whole recursive loop
  run with zero cloud setup, and (b) the leaderboard always has a baseline
  agent to compare an LLM against.

Both implement `complete(system, user) -> str`. Agents prompt the brain and
parse structured JSON out of the reply, so swapping brains changes nothing
about the graph.
"""

from __future__ import annotations

import abc
import json
import os
from typing import Optional

# Default Bedrock brain model: the best Claude Opus we can confirm is available
# as an on-demand inference profile in us-west-2. The `us.` prefix selects the
# cross-region inference profile that Bedrock *requires* for Opus 4.x (a bare
# `anthropic.claude-opus-...` id fails with "on-demand throughput isn't
# supported"). The model must still be enabled in the Bedrock console for the
# account; bump this to a newer Opus inference-profile id if one is enabled.
DEFAULT_BEDROCK_MODEL_ID = "us.anthropic.claude-opus-4-1-20250805-v1:0"


class Brain(abc.ABC):
    name: str = "base"
    # Rough $ per call, used only for budget accounting / reporting.
    approx_cost_per_call_usd: float = 0.0

    @abc.abstractmethod
    def complete(self, system: str, user: str) -> str:
        raise NotImplementedError


class BedrockBrain(Brain):
    """Claude via AWS Bedrock (langchain-aws ChatBedrockConverse)."""

    name = "bedrock"

    # On-demand $/1M tokens (Opus 4.x): in $15, out $75. We estimate ~3k in /
    # 1k out per agent call => ~$0.12; round up for safety.
    approx_cost_per_call_usd = 0.15

    def __init__(
        self,
        model_id: str = DEFAULT_BEDROCK_MODEL_ID,
        region: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ):
        self.model_id = model_id
        self.region = region or os.environ.get("AWS_REGION", "us-east-1")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = None

    def _ensure(self):
        if self._client is None:
            try:
                from langchain_aws import ChatBedrockConverse
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError(
                    "Bedrock brain needs `pip install swarmtrainer[bedrock]`."
                ) from exc
            self._client = ChatBedrockConverse(
                model=self.model_id,
                region_name=self.region,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        return self._client

    def complete(self, system: str, user: str) -> str:
        client = self._ensure()
        resp = client.invoke(
            [("system", system), ("human", user)]
        )
        content = resp.content
        if isinstance(content, list):  # converse may return content blocks
            content = "".join(
                b.get("text", "") if isinstance(b, dict) else str(b) for b in content
            )
        return content


class RuleBasedBrain(Brain):
    """Deterministic baseline that returns canned, parseable JSON replies.

    It does NOT read the code; it pattern-matches on the structured context the
    agents pass in (task id, last failing grader). This is intentionally a
    'dumb but real' baseline -- it demonstrates the loop end to end and gives
    the leaderboard a floor to beat.
    """

    name = "rule_based"
    approx_cost_per_call_usd = 0.0

    def complete(self, system: str, user: str) -> str:
        # Agents tag their requests so the baseline can route deterministically.
        try:
            ctx = json.loads(user)
        except json.JSONDecodeError:
            ctx = {"_raw": user}
        kind = ctx.get("agent")
        if kind == "planner":
            return json.dumps(self._plan(ctx))
        if kind == "critic":
            return json.dumps(self._critique(ctx))
        return json.dumps({"note": "rule-based brain has no opinion"})

    # The baseline's planning knowledge: map a failing grader -> next action.
    def _plan(self, ctx: dict) -> dict:
        failing = ctx.get("failing_graders", [])
        task_id = ctx.get("task_id", "")
        target_file = ctx.get("entrypoint", "train.py")
        if not failing:
            return {"action": "noop", "target_file": target_file,
                    "instructions": "all graders pass", "done": True,
                    "reasoning": "no failing graders"}
        first = failing[0]
        playbook = {
            "shards_data": ("wrap the dataset in DistributedSampler",
                            "Use torch.utils.data.distributed.DistributedSampler so each "
                            "rank sees a disjoint shard, and pass sampler= to DataLoader."),
            "loss_matches_reference": ("wrap model in DistributedDataParallel",
                                       "Wrap the model in torch.nn.parallel.DistributedDataParallel "
                                       "so gradients are all-reduced across ranks."),
            "rank_aware_checkpoint": ("guard checkpoint with rank==0",
                                      "Only call torch.save on global rank 0."),
            "runs_clean": ("fix the crash",
                           "Initialise the process group and read RANK/WORLD_SIZE from env."),
            "scaling_efficiency": ("improve throughput",
                                   "Increase per-rank batch size / remove find_unused_parameters."),
        }
        action, instructions = playbook.get(
            first, ("inspect failure", f"address failing grader {first}")
        )
        return {"action": action, "target_file": target_file,
                "instructions": instructions, "done": False,
                "reasoning": f"baseline playbook for failing grader '{first}' on {task_id}"}

    def _critique(self, ctx: dict) -> dict:
        passed = ctx.get("passed", False)
        failing = ctx.get("failing_graders", [])
        # Attribute the outcome: a still-failing run is the Coder's responsibility,
        # a crash from a bad launch is Infra's.
        if passed:
            responsible = "coder"
            reason = "coder's edit made all graders pass"
            scores = {"planner": 0.3, "coder": 1.0, "infra": 0.2, "critic": 0.0}
        elif "runs_clean" in failing:
            responsible = "infra"
            reason = "run crashed before producing metrics"
            scores = {"planner": 0.0, "coder": -0.5, "infra": -0.5, "critic": 0.0}
        else:
            responsible = "coder"
            reason = f"still failing: {', '.join(failing)}"
            scores = {"planner": -0.2, "coder": -0.5, "infra": 0.1, "critic": 0.0}
        return {"responsible": responsible, "reason": reason, "scores": scores}


def make_brain(kind: str, model_id: Optional[str] = None, **kwargs) -> Brain:
    kind = (kind or "rule_based").lower()
    if kind in ("rule_based", "baseline", "rule"):
        return RuleBasedBrain()
    if kind in ("bedrock", "claude"):
        bedrock_kwargs = {k: v for k, v in kwargs.items()
                          if k in ("region", "temperature", "max_tokens")}
        if model_id:
            bedrock_kwargs["model_id"] = model_id
        return BedrockBrain(**bedrock_kwargs)
    raise ValueError(f"unknown brain {kind!r}")
