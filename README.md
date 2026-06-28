# SwarmTrainer

A recursive multi-agent system that makes PyTorch **distributed-training (DDP)**
code correct and fast. Four specialized agents — **Planner, Coder, Infra,
Critic** — loop over a broken or slow training script, propose a change, run it
on a backend, grade the result, assign credit, and recurse until the task is
solved or the budget runs out.

The whole loop runs **fully offline on CPU** (gloo, "fake multi-GPU") with a
deterministic rule-based agent, and the *same* CLI targets a real multi-GPU box
over AWS SSM by switching one flag.

## Install

```bash
pip install -e ".[train,plot,dev]"   # add `bedrock` for the Claude brain
```

## Quickstart

```bash
swarmtrainer doctor                 # check torch / langgraph / backend / brain
swarmtrainer list-tasks             # the 5 bundled tasks
swarmtrainer run broken_allreduce   # fix a broken all-reduce on the CPU backend
```

`run` prints a live trajectory, then a summary table, and can persist the full
`TrajectoryResult` and a plot:

```bash
swarmtrainer run broken_allreduce --brain rule_based --backend local_cpu \
    --nproc 2 --out runs/broken_allreduce.json --plot
swarmtrainer report runs/broken_allreduce.json
swarmtrainer leaderboard runs/*.json
```

## Tasks

| Task | Bug | Graders |
| --- | --- | --- |
| `broken_allreduce` | model never wrapped in DDP; gradients not synced | runs_clean, loss_matches_reference |
| `missing_sampler` | no `DistributedSampler`; every rank sees the full dataset | runs_clean, shards_data |
| `unguarded_checkpoint` | every rank writes the checkpoint (race) | runs_clean, rank_aware_checkpoint |
| `slow_ddp` | correct but `find_unused_parameters=True` drags throughput | runs_clean, scaling_efficiency |
| `single_process_loop` | single-process script launched under `world_size>1` | runs_clean, shards_data, loss_matches_reference |

## Architecture

- **Schema** (`schema.py`) — typed Pydantic models for everything that flows
  between agents, backends, and graders; the whole trajectory is serializable.
- **Agents** (`agents.py`) — Planner picks the next change, Coder turns it into a
  file edit, Infra runs it, Critic grades and assigns per-agent credit. They
  talk in structured JSON so the brain is swappable.
- **Brain** (`brain.py`) — `RuleBasedBrain` (deterministic, zero-dependency
  baseline) or `BedrockBrain` (Claude via AWS Bedrock; lazy import).
- **Backends** (`backends/`) — `LocalCpuBackend` launches `torchrun` with gloo on
  CPU; `Ec2SsmBackend` runs the identical script on a warm EC2 GPU box over SSM.
  Both speak the same `SWARMTRAINER_METRICS {json}` stdout protocol.
- **Graders** (`graders/`) — turn a run into correctness / efficiency scores
  (`runs_clean`, `shards_data`, `loss_matches_reference`,
  `rank_aware_checkpoint`, `scaling_efficiency`).
- **Graph** (`graph.py`) — a LangGraph `StateGraph` wiring
  `capture_reference -> plan -> code -> run -> evaluate -> critique -> route`,
  looping under a `Budget` (rounds / cost / wall time).
- **Report** (`report.py`) — rich console summary, Markdown, an optional
  matplotlib plot, and a multi-run leaderboard.

## Running on a real GPU box

The CPU and GPU paths are interchangeable. Point `run` at a warm EC2 instance
(Deep Learning AMI, registered with SSM) and an S3 bucket for code transfer:

```bash
swarmtrainer run broken_allreduce --backend ec2_ssm \
    --instance-id i-0123456789abcdef0 --s3-bucket my-swarmtrainer-bucket \
    --region us-east-1 --nproc 4
```

The training scripts are unchanged; only the backend swaps gloo/CPU for
nccl/GPU.

## Tests

```bash
pytest -q
```

CI (GitHub Actions, Python 3.11, CPU-only) installs `.[train,dev]` and runs the
full suite, including an end-to-end swarm run on each of the 5 tasks.
