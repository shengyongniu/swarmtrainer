# SwarmTrainer

A recursive multi-agent system that makes PyTorch distributed-training (DDP)
code **correct** and **fast**. A swarm of four specialized agents iterates on a
broken or slow training script until automated graders pass — or the budget
runs out.

The whole loop runs **fully offline on CPU** with a deterministic rule-based
brain (no cloud setup), and the *same* CLI targets a real multi-GPU box when you
want an LLM brain and real hardware.

## Install

```bash
pip install -e ".[train,plot,dev]"   # torch + matplotlib + pytest
swarmtrainer doctor                  # check torch, langgraph, backend, brain
swarmtrainer list-tasks              # the 5 bundled tasks
```

## Quickstart

```bash
swarmtrainer run broken_allreduce --brain rule_based --backend local_cpu --nproc 2 --out runs/broken_allreduce.json
swarmtrainer report runs/broken_allreduce.json
swarmtrainer leaderboard runs/*.json
```

`run` materializes the task into a scratch dir, drives the recursive swarm with
a live status display, writes a `TrajectoryResult` JSON, and (with `--plot`)
saves a PNG of reward-per-round and baseline-vs-final scaling efficiency.

## The five tasks

Each task is a tiny synthetic DDP script (a few seconds on CPU) with one
realistic distributed bug, plus a manifest of graders:

| Task | Bug | Graders |
| --- | --- | --- |
| `missing_sampler` | every rank iterates the full dataset (no `DistributedSampler`) | runs_clean, shards_data |
| `broken_allreduce` | model not wrapped in DDP, gradients never all-reduced | runs_clean, loss_matches_reference |
| `unguarded_checkpoint` | every rank races to write the checkpoint | runs_clean, rank_aware_checkpoint |
| `slow_ddp` | correct but `find_unused_parameters=True` tanks scaling efficiency | runs_clean, scaling_efficiency |
| `single_process_loop` | a single-process script run under `world_size>1` (needs sampler **and** DDP) | runs_clean, shards_data, loss_matches_reference |

## Architecture (in words)

A LangGraph loop wires four agents around a typed, serializable trajectory:

```
capture_reference -> plan -> code -> run -> evaluate -> critique -> route
                       ^                                              |
                       +------------------- recurse ------------------+
```

- **capture_reference** runs the unmodified task once single-process (the
  loss/throughput reference) and once at full world size (the baseline
  evaluation) so the report can show before/after.
- **Planner** reads the failing graders + history and picks the single most
  impactful next change.
- **Coder** turns that plan into a concrete whole-file edit (a `Patch`). With
  the LLM brain it rewrites the file; with the rule-based brain it applies a
  deterministic source transform keyed to the failing grader.
- **Infra** executes the edited script on a backend and parses the
  `SWARMTRAINER_METRICS {json}` stdout sentinel into structured metrics.
- **Critic** scores the run via the graders, attributes credit to a responsible
  agent, and that feedback recurses back into the Planner.

The loop stops when all correctness graders pass or the **Budget**
(max rounds / USD / wall time) is exhausted.

Two interchangeable **brains** sit behind the agents: a deterministic
`RuleBasedBrain` baseline (zero dependencies, used in CI and as the leaderboard
floor) and a `BedrockBrain` (Claude via AWS Bedrock; `pip install
".[bedrock]"`).

## Backends

- `local_cpu` (default): N gloo processes via `torchrun`, GPUs hidden, so the
  whole loop runs offline on a laptop.
- `ec2_ssm`: the *same* training scripts run with nccl on a warm EC2 GPU box
  over AWS Systems Manager — no SSH, no containers:

```bash
swarmtrainer run slow_ddp --brain bedrock --bedrock-model-id us.anthropic.claude-opus-4-1-20250805-v1:0 \
  --backend ec2_ssm --instance-id i-0123456789 --s3-bucket my-bucket --region us-east-1
```

`--bedrock-model-id` is optional; it defaults to the best available Claude Opus
inference profile. Omit it to use that default, or pass a newer Opus id you've
enabled in the Bedrock console.

## Tests

```bash
pytest -q            # unit + slow CPU integration (runs the swarm on all 5 tasks)
```
