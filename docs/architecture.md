# Architecture

SwarmTrainer is a recursive multi-agent system that makes PyTorch
distributed-training (DDP) code **correct and fast**. Four specialized agents
iterate on a training script, *running it* each round and grading the result,
until automated graders pass or a budget is exhausted.

## The loop

```mermaid
flowchart LR
    R[capture_reference] --> P[plan]
    P --> C[code]
    C --> RUN[run]
    RUN --> E[evaluate]
    E --> CR[critique]
    CR -->|all correctness graders pass| DONE([solved])
    CR -->|budget exhausted| STOP([stop])
    CR -.->|critic diagnosis recurses| P
```

The graph is a LangGraph `StateGraph` (`src/swarmtrainer/graph.py`) threading a
typed, serializable `SwarmState` through each node. The conditional edge after
`critique` routes to `solved`, `exhausted`, or back to `plan`.

### capture_reference

Runs the *unmodified* task twice:

- once **single-process** — the loss/throughput **reference** that correctness
  and scaling graders compare against;
- once at **full world size** — the **baseline** ("before") evaluation.

This is what lets every report show an honest before/after, and it's why the
flagship can claim `0.242 → 0.866` scaling efficiency: 0.242 is the measured
baseline, 0.866 is the measured final.

### plan → code → run → evaluate → critique

- **Planner** (`PlannerAgent`) reads the failing graders + recent history and
  emits a single `Plan` (action, target file, instructions). The rule-based
  brain maps the first failing grader to a playbook action; the LLM brain
  reasons in natural language.
- **Coder** (`CoderAgent`) produces a `Patch` (a whole-file rewrite). The LLM
  brain authors the new file; the rule-based brain applies a deterministic
  transform from `fixes.py` keyed to the failing grader.
- **Infra** (`InfraAgent`) runs the edited script on the backend and parses the
  `SWARMTRAINER_METRICS {json}` stdout sentinel into structured metrics.
- **evaluate** runs the task's graders against the candidate run (and reference)
  to produce an `Evaluation` (correctness + efficiency + aggregate reward).
- **Critic** (`CriticAgent`) attributes credit to a responsible agent and
  records a reason; its feedback recurses into the next Planner call.

## Reward

`reward = 0.8 × correctness_score + 0.2 × efficiency_score`, where the
efficiency bonus is only added once **all** correctness graders pass. This keeps
the Critic's signal monotone — fixing correctness always beats tuning
efficiency — while still rewarding speedups (e.g. `slow_ddp`'s best reward of
0.973 reflects near-perfect correctness plus recovered throughput).

## Budget

The loop stops when all correctness graders pass, or when the `Budget`
(`max_rounds` / `max_usd` / wall-clock) is exhausted. Each LLM agent call adds
the brain's `approx_cost_per_call_usd` so cost accounting and the `--max-usd`
cap work uniformly across brains.

## Backends

| Backend | Transport | Comm | Use |
| --- | --- | --- | --- |
| `local_cpu` | local `torchrun` subprocess | gloo (GPUs hidden) | offline, laptop, CI |
| `ec2_ssm` | tar→S3→`ssm:SendCommand`→`torchrun` | NCCL on real GPUs | flagship, real validation |

Both implement the same `RunBackend` interface and the same metrics protocol, so
swapping the backend changes nothing about the graph.

## Brains

| Brain | Dependency | Cost | Role |
| --- | --- | --- | --- |
| `RuleBasedBrain` | none | free | deterministic baseline / leaderboard floor / CI |
| `BedrockBrain` | `boto3`, `langchain-aws` | per-call estimate | Claude (e.g. Opus 4.8) via AWS Bedrock |

Agents speak structured JSON to the brain, so the two are fully interchangeable.

## Data model

`src/swarmtrainer/schema.py` defines the Pydantic types serialized into the
trajectory JSON: `TaskSpec`, `Plan`, `Patch`, `RunResult`, `GraderResult`,
`Evaluation`, `CreditAssignment`, `RoundRecord`, and the top-level
`TrajectoryResult` that `report`/`leaderboard` render.
