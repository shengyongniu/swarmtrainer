# GPU Flagship Demo — SwarmTrainer on 4× A10G (NCCL)

Status: **DONE.** The recursive multi-agent swarm ran on a real 4-GPU AWS box
(`g5.12xlarge`, 4× NVIDIA A10G) over EC2 + SSM with NCCL, solved all five
distributed-training tasks, and made the flagship `slow_ddp` run **correct and
~3.6× faster** with both the rule-based baseline brain and real Bedrock Claude
**Opus 4.8**.

## Hardware / provisioning
| Resource | Value |
| --- | --- |
| Instance | `i-03edc903e4f30b6f8` — `g5.12xlarge`, us-west-2c |
| GPUs | 4× NVIDIA A10G (`nvidia-smi -L`), `torch.cuda.device_count() == 4` |
| AMI | `ami-056a6528a8e587ebf` — Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.12 (Ubuntu 24.04) |
| torch | 2.12.1+cu130, CUDA available |
| Remote python | `/opt/pytorch/bin/python` |
| S3 staging bucket | `swarmtrainer-artifacts-398283882723-us-west-2` |
| IAM role / instance profile | `swarmtrainer-ec2-ssm` (SSM core + scoped S3 + Bedrock invoke) |
| Security group / subnet | `sg-0246a2dfbd092ad81` / `subnet-554b1b0c` (vpc-91091bf4) |
| Backend | `ec2_ssm` — tar+S3 upload, `torchrun --nproc_per_node=4` via SSM, NCCL |

## Flagship: `slow_ddp` (make a real DDP run correct AND faster)

The unmodified run is correct but wraps the model in
`DistributedDataParallel(find_unused_parameters=True)`, which serialises the
all-reduce and tanks scaling efficiency. The swarm (Planner → Coder → Infra →
Critic) removes the flag, recovering backward/all-reduce overlap.

Before/after on **4 real GPUs**:

| Brain | Solved | Rounds | Scaling efficiency | Throughput (samples/s) | Cost |
| --- | :---: | ---: | --- | --- | ---: |
| rule_based | yes | 1 | **0.242 → 0.866** | **0.0323 → 0.1153** (≈3.57×) | $0.0000 |
| bedrock **Opus 4.8** | yes | 1 | **0.242 → 0.866** | **0.0323 → 0.1153** (≈3.57×) | $0.4500 |

Both brains produce the same correct, faster result; the Bedrock Opus 4.8 Coder
authors the fix as a full-file rewrite, and its Critic reasons in natural
language about why the run passed. Plots: `gpu_slow_ddp_rule.png`,
`gpu_slow_ddp_bedrock.png`.

## Full 5-task leaderboard on real GPUs

See `LEADERBOARD_GPU.md`. All five tasks solved on `ec2_ssm` / 4× A10G / NCCL:

| Task | Brain | Solved | Rounds | Best reward |
| --- | --- | :---: | ---: | ---: |
| broken_allreduce | rule_based | yes | 1 | 0.800 |
| missing_sampler | rule_based | yes | 1 | 0.800 |
| unguarded_checkpoint | rule_based | yes | 1 | 0.800 |
| single_process_loop | rule_based | yes | 2 | 0.800 |
| slow_ddp | rule_based | yes | 1 | 0.973 |
| slow_ddp | bedrock Opus 4.8 | yes | 1 | 0.973 |

## Bedrock model
Used `us.anthropic.claude-opus-4-8` — the cross-region **inference profile** form
(the Opus 4.x models in this account list only `INFERENCE_PROFILE`, so a bare
`anthropic.claude-opus-4-8` id is rejected for on-demand invoke; the `us.` prefix
is required and was confirmed working).

## Backend fixes made for the real GPU path
The `ec2_ssm` backend and task scripts had three real bugs that only surfaced on
the actual Ubuntu DLAMI / NCCL (CPU/gloo masked them):
1. **`set -o pipefail`** failed under SSM's `/bin/sh` (dash) → switched to `set -e`.
2. **`swarmtrainer` not installed on the box** → the backend now ships the package
   source in the tar (`_pkg/`) and prepends it to `PYTHONPATH`; `swarmtrainer/__init__.py`
   imports the graph lazily so a leaf `import swarmtrainer.metrics` no longer drags
   in langgraph (absent on the box).
3. **CPU-only DDP** → task `setup()` now selects `cuda:LOCAL_RANK` + NCCL and moves
   model/data to the device; the rule-based `wrap_ddp` fixer emits
   `DDP(model, device_ids=[local_rank])` on GPU. Fixes "No backend type associated
   with device type cpu".

## Lifecycle
Instance is **STOPPED** (not terminated) after the demo. Commands:
```bash
# start
aws ec2 start-instances --instance-ids i-03edc903e4f30b6f8 --region us-west-2
# stop (keep the EBS volume + config)
aws ec2 stop-instances --instance-ids i-03edc903e4f30b6f8 --region us-west-2
# terminate (permanent; only when fully done)
aws ec2 terminate-instances --instance-ids i-03edc903e4f30b6f8 --region us-west-2
```
