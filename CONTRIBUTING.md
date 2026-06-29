# Contributing to SwarmTrainer

Thanks for your interest! New **tasks** and **graders** are the highest-leverage
contributions, and they don't require any cloud setup.

## Dev setup

```bash
pip install -e ".[train,plot,dev]"
swarmtrainer doctor      # should report healthy
pytest -q                # unit + slow CPU integration on all 5 tasks
```

The full CPU path (rule-based brain + `local_cpu` backend) runs offline, so you
can develop and test everything without AWS, GPUs, or API keys.

## Project layout

```
src/swarmtrainer/
  agents.py        Planner / Coder / Infra / Critic
  graph.py         the LangGraph recursive loop (Swarm)
  brain.py         RuleBasedBrain (free baseline) + BedrockBrain (Claude)
  graders/         correctness + efficiency graders
  backends/        local_cpu (gloo) + ec2_ssm (NCCL over SSM)
  fixes.py         deterministic source transforms for the rule-based Coder
  tasks/<id>/      task.yaml + buggy training script(s)
```

## Add a task

1. Create `src/swarmtrainer/tasks/<your_task>/` with a `task.yaml` and the buggy
   training script it references (`entrypoint`).
2. Have the script print a `SWARMTRAINER_METRICS {json}` line with the fields the
   graders need.
3. List the graders in `task.yaml` under `graders:`. `runs_clean` should
   usually be first.
4. `swarmtrainer list-tasks` picks it up automatically; add a `slow` integration
   test if it should be exercised in CI.

## Add a grader

1. Subclass `Grader` in `graders/base.py` (set `name`, `kind`, implement
   `grade`).
2. Register it in `graders/__init__.py`'s `_REGISTRY`.
3. Reference it by name from a task manifest.

## Conventions

- Match the existing code style (type hints, module docstrings explaining
  *why*, `from __future__ import annotations`).
- Keep comments about intent/trade-offs, not narration of the code.
- Every claim/number in docs must match real artifacts (`docs/flagship/`).
- Run `pytest -q` before opening a PR; CI runs the same suite on CPU.

## Pull requests

Keep PRs focused. Describe what you changed and how you verified it (paste the
relevant `swarmtrainer run ...` summary or `pytest` output).
