# SwarmTrainer

**A recursive multi-agent team that makes PyTorch distributed-training code correct _and_ fast — validated on real multi-GPU hardware.**

[![CI](https://github.com/shengyongniu/swarmtrainer/actions/workflows/ci.yml/badge.svg)](https://github.com/shengyongniu/swarmtrainer/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Most "AI writes your code" demos stop at generating a plausible-looking patch.
SwarmTrainer doesn't. It's a team of four specialized agents (**Planner → Coder
→ Infra → Critic**) wired into a [LangGraph](https://github.com/langchain-ai/langgraph)
loop that **actually runs** the training script — on CPU or on real GPUs —
grades it against a single-process reference for *correctness* **and** measures
*scaling efficiency*, then feeds the Critic's diagnosis back to the Planner and
tries again. It keeps recursing until the run is correct and fast, or a
**budget** (rounds / USD / wall-clock) runs out.

Distributed training is exactly the domain where "looks right" isn't good
enough: a missing `DistributedSampler` silently trains on duplicated data, a
model that's never wrapped in DDP silently skips gradient all-reduce, and
`find_unused_parameters=True` silently halves throughput. These bugs only
surface by *running the code and measuring* — which is what the swarm does.

![SwarmTrainer demo](docs/demo.gif)

## Flagship result: 3.6× faster DDP on 4× A10G

On a real AWS `g5.12xlarge` (**4× NVIDIA A10G, NCCL**), the swarm took the
`slow_ddp` task — a correct-but-slow DDP script — and made it correct **and
~3.6× faster** by recovering backward/all-reduce overlap:

| Metric | Before | After |
| --- | ---: | ---: |
| Scaling efficiency | **0.242** | **0.866** |
| Throughput (samples/s) | 0.0323 | **0.1153** (≈3.57×) |

![slow_ddp scaling: rule-based brain](docs/flagship/gpu_slow_ddp_rule.png)

Both the **free deterministic `rule_based` baseline** and **real Claude Opus 4.8**
(via AWS Bedrock, profile `us.anthropic.claude-opus-4-8`) solved it in a single
round, producing the identical correct + faster result. The whole 5-task GPU
flagship was run for a few dollars of Bedrock spend — see
[`docs/flagship/`](docs/flagship/) for trajectories, scaling curves, and the
exact hardware/IAM setup.

## Architecture

```mermaid
flowchart LR
    R[capture_reference] --> P[plan]
    P --> C[code]
    C --> RUN[run]
    RUN --> E[evaluate]
    E --> CR[critique]
    CR -->|correct| DONE([solved])
    CR -->|budget exhausted| STOP([stop])
    CR -.->|"diagnosis (recurse)"| P

    subgraph agents
        P
        C
        RUN
        CR
    end
```

In one line: **capture a reference run → plan one change → write the patch →
run it on a backend → grade correctness + efficiency → critique and assign
credit → loop back to the Planner with that feedback until solved or the budget
cap is hit.**

`capture_reference` runs the unmodified task once single-process (the
loss/throughput reference) and once at full world size (the "before" baseline),
so every report shows an honest before/after.

## Quickstart (free, CPU-only, ~seconds)

No cloud, no GPU, no API keys — the rule-based brain and local CPU backend run
the entire loop offline.

```bash
pip install -e ".[train,plot,dev]"   # torch + matplotlib + pytest
swarmtrainer doctor                  # check torch, langgraph, backend, brain
swarmtrainer run broken_allreduce --brain rule_based --backend local_cpu --nproc 2
```

The run prints the live loop: the Planner spots the failing
`loss_matches_reference` grader, the Coder wraps the model in DDP, Infra reruns
2 gloo processes via `torchrun`, the loss converges to the single-process
reference, and the run is marked **SOLVED** in one round. Save a trajectory and
build a leaderboard:

```bash
swarmtrainer run broken_allreduce --backend local_cpu --nproc 2 --out runs/broken_allreduce.json
swarmtrainer report runs/broken_allreduce.json
swarmtrainer leaderboard runs/*.json
```

## The five tasks

Each task is a tiny synthetic DDP script (a few seconds on CPU) with one
realistic distributed bug and a manifest of graders. The swarm has to *run* the
code to know if it worked.

| Task | The bug | Grader that catches it | The fix the agents apply |
| --- | --- | --- | --- |
| `broken_allreduce` | model never wrapped in DDP → gradients not all-reduced | `loss_matches_reference` | wrap model in `DistributedDataParallel` |
| `missing_sampler` | every rank iterates the full dataset (no sharding) | `shards_data` | add a `DistributedSampler`, wire it into the `DataLoader` |
| `unguarded_checkpoint` | every rank races to write the checkpoint | `rank_aware_checkpoint` | guard `torch.save` behind `rank == 0` |
| `slow_ddp` | correct, but `find_unused_parameters=True` tanks throughput | `scaling_efficiency` | remove `find_unused_parameters=True` || `single_process_loop` | a single-process script launched under `world_size > 1` | `shards_data` + `loss_matches_reference` | add a `DistributedSampler` **and** wrap in DDP |

`runs_clean` (the process exits 0) gates every task. See
[`swarmtrainer list-tasks`](src/swarmtrainer/tasks/) for the manifests.

## Run it on real GPUs

The *same* training scripts and the *same* CLI target a warm multi-GPU EC2 box
over AWS Systems Manager (SSM) with NCCL — no SSH keys, no containers, no image
builds. The backend tars the (edited) work dir, uploads to S3, runs
`torchrun --nproc_per_node=N` via `ssm:SendCommand`, and parses the same
`SWARMTRAINER_METRICS {json}` stdout sentinel as the local backend.

```bash
swarmtrainer run slow_ddp \
  --brain bedrock --bedrock-model-id us.anthropic.claude-opus-4-8 \
  --backend ec2_ssm \
  --instance-id i-0123456789abcdef0 \
  --s3-bucket my-swarmtrainer-bucket \
  --region us-west-2 \
  --remote-python /opt/pytorch/bin/python \
  --nproc 4
```

What the flagship used (full details in [`docs/flagship/README.md`](docs/flagship/README.md)):

- **Instance:** `g5.12xlarge` (4× NVIDIA A10G), Deep Learning OSS Nvidia Driver
  AMI, `torch 2.12.1+cu130`.
- **IAM role / instance profile:** `swarmtrainer-ec2-ssm` (SSM core + scoped S3 +
  Bedrock invoke).
- **S3 staging bucket** for the tar+upload handoff.
- **Brain:** real Claude **Opus 4.8** via the cross-region Bedrock *inference
  profile* id `us.anthropic.claude-opus-4-8` (the `us.` prefix is required for
  on-demand Opus 4.x invoke). `--bedrock-model-id` is optional and defaults to
  the best available Claude Opus profile.

**Cost:** the recorded flagship `slow_ddp` Opus 4.8 run cost **$0.45**; total
Bedrock spend across the whole flagship effort (all exploratory + final runs)
was **~$1.88**. The `rule_based` brain is **free** and solves every task on both
backends.

## How it works

**Agents** (`src/swarmtrainer/agents.py`) — each is a thin wrapper over a shared
`Brain`, communicating in structured JSON so brains are interchangeable:

- **Planner** reads the failing graders + history and picks the single most
  impactful next change.
- **Coder** turns that plan into a concrete whole-file edit (a `Patch`). The LLM
  brain rewrites the file; the rule-based brain applies a deterministic source
  transform keyed to the failing grader.
- **Infra** executes the edited script on a backend and parses metrics from the
  `SWARMTRAINER_METRICS` stdout sentinel.
- **Critic** scores the run via the graders, attributes credit to a responsible
  agent, and that feedback recurses back into the Planner.

**Graders** (`src/swarmtrainer/graders/`) — `runs_clean`, `shards_data`,
`loss_matches_reference`, `rank_aware_checkpoint` (correctness), and
`scaling_efficiency` (efficiency). Reward is `0.8 × correctness + 0.2 ×
efficiency`, with the efficiency bonus unlocked only once the run is fully
correct — so the swarm can't "cheat" reward by going fast while wrong.

**Backends** (`src/swarmtrainer/backends/`) —
`local_cpu` launches N gloo processes via `torchrun` with GPUs hidden (offline,
laptop-friendly); `ec2_ssm` runs the identical scripts with NCCL on a warm EC2
GPU box over SSM.

**Brains** (`src/swarmtrainer/brain.py`) — `RuleBasedBrain` is a deterministic,
zero-dependency baseline (used in CI and as the leaderboard floor);
`BedrockBrain` wraps Claude via AWS Bedrock (`pip install ".[bedrock]"`).

For a longer walkthrough see [`docs/architecture.md`](docs/architecture.md).

### Add a new task

1. Create `src/swarmtrainer/tasks/<your_task>/` with a `task.yaml` (id, summary,
   `entrypoint`, `editable_files`, `nproc`, and the list of `graders`) and the
   buggy training script(s) it references.
2. Have the script print a `SWARMTRAINER_METRICS {json}` line with whatever
   fields its graders need (`final_loss`, `throughput`, `samples_seen_per_rank`,
   `checkpoint_writers`, `world_size`, …).
3. `swarmtrainer list-tasks` will pick it up automatically.

### Add a new grader

1. Subclass `Grader` in `src/swarmtrainer/graders/base.py`, set `name` and `kind`
   (`"correctness"` or `"efficiency"`), and implement `grade(task, candidate,
   reference)` returning a `GraderResult`.
2. Register it in the `_REGISTRY` in `src/swarmtrainer/graders/__init__.py`.
3. Reference it by name in any task's `graders:` list.

## Tests

```bash
pytest -q   # unit + slow CPU integration (runs the swarm on all 5 tasks)
```

CI (`.github/workflows/ci.yml`) installs the CPU torch wheel and runs `doctor`,
`list-tasks`, and the full suite on every push/PR.

## Roadmap

- More tasks: NCCL timeouts, gradient-accumulation correctness, FSDP sharding,
  mixed-precision overflow.
- Richer Coder edits (multi-file patches, real diffs) under the LLM brain.
- Additional backends (SageMaker, Slurm, local single-GPU).
- A pluggable brain interface for non-Bedrock LLM providers.

## Contributing

Contributions welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md). New tasks and
graders are the highest-leverage additions.

## License

[MIT](LICENSE).
