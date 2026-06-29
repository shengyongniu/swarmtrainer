# Launch post drafts

Repo: https://github.com/shengyongniu/swarmtrainer

All numbers below match `docs/flagship/` and the code. **Do not post until reviewed.**

---

## Hacker News — Show HN

**Title:**

> Show HN: SwarmTrainer – multi-agent team that fixes PyTorch DDP code on real GPUs

**Body:**

I built SwarmTrainer, a recursive multi-agent system that makes PyTorch
distributed-training (DDP) code correct *and* fast — and actually validates the
fix by running it.

Most "AI writes your code" demos stop at generating a plausible patch.
SwarmTrainer is a team of four agents (Planner → Coder → Infra → Critic) wired
into a LangGraph loop that runs the training script each round, grades it
against a single-process reference for correctness *and* measures scaling
efficiency, then feeds the Critic's diagnosis back to the Planner and tries
again — until it's correct and fast, or a budget (rounds/USD/wall-clock) runs
out.

Distributed training is the perfect domain for this because "looks right" isn't
good enough: a missing DistributedSampler silently trains on duplicated data, a
model never wrapped in DDP silently skips gradient all-reduce, and
find_unused_parameters=True silently tanks throughput. You only catch these by
running and measuring.

The flagship result: on a real AWS g5.12xlarge (4× NVIDIA A10G, NCCL), the swarm
took a correct-but-slow DDP script and made it ~3.6× faster — scaling efficiency
0.242 → 0.866 — by recovering backward/all-reduce overlap. Both a free
deterministic baseline brain and real Claude Opus 4.8 (via Bedrock) solved it in
one round. Total Bedrock spend for the whole flagship was about $1.88; the
recorded Opus run for that task was $0.45.

It runs completely free and offline on CPU (gloo via torchrun, no cloud, no API
keys) with the rule-based brain, and the *same* CLI targets a real multi-GPU EC2
box over SSM (no SSH, no containers) when you want NCCL + an LLM brain.

It's MIT-licensed. Quickstart is `pip install -e ".[train,plot,dev]"` then
`swarmtrainer run broken_allreduce` (a few seconds on CPU). Five bundled tasks,
five graders, two backends, two brains. Feedback very welcome — especially on
which DDP/FSDP failure modes to add next.

https://github.com/shengyongniu/swarmtrainer

---

## X / Twitter thread

**1/**
Most "AI fixes your code" demos stop at a plausible patch.

SwarmTrainer is a team of 4 agents that *runs* your PyTorch DDP code on real
GPUs, grades correctness + scaling efficiency, and loops until it's actually
correct AND fast.

Open source, MIT. 🧵

**2/**
The loop: Planner → Coder → Infra → Critic, wired in LangGraph.

It captures a single-process reference, plans one change, writes the patch, runs
it, grades it, and the Critic's diagnosis recurses back to the Planner — until
solved or a budget (rounds/$/time) is hit.

**3/**
Why distributed training? Because "looks right" silently lies:

• missing DistributedSampler → trains on duplicated data
• model not wrapped in DDP → gradients never all-reduced
• find_unused_parameters=True → throughput tanks

You only catch these by running + measuring.

**4/**
Flagship: on a real 4× A10G box (NCCL), the swarm made a slow DDP script
~3.6× faster.

Scaling efficiency 0.242 → 0.866, in one round.

Both a FREE deterministic baseline and real Claude Opus 4.8 solved it. Whole
flagship cost ~$1.88 of Bedrock.

**5/**
Best part: it runs free and offline on CPU (gloo via torchrun — no cloud, no API
keys). The *same* CLI targets a real EC2 GPU box over SSM (no SSH, no
containers) when you want NCCL + an LLM brain.

`swarmtrainer run broken_allreduce` solves in seconds.

**6/**
5 tasks, 5 graders, 2 backends, 2 brains. MIT licensed. Contributions (new
tasks/graders) welcome.

⭐ https://github.com/shengyongniu/swarmtrainer

---

## r/MachineLearning

**Title:** [P] SwarmTrainer: a multi-agent team that fixes PyTorch DDP code and validates it on real GPUs

**Body:**

I've been working on SwarmTrainer, an open-source (MIT) recursive multi-agent
system for making PyTorch distributed-training code correct *and* fast.

Unlike codegen demos that stop at a patch, it closes the loop: four agents
(Planner → Coder → Infra → Critic) in a LangGraph loop that actually *runs* the
training script each round, grades it against a single-process reference for
correctness and measures scaling efficiency, and recurses on the Critic's
feedback until the run passes or a budget (rounds/USD/wall-clock) is exhausted.

DDP is a great target because the failure modes are silent: no
DistributedSampler trains on duplicated data, an un-wrapped model skips gradient
all-reduce, find_unused_parameters=True kills throughput. Static inspection
misses these; running and measuring catches them.

Flagship validation on real hardware (AWS g5.12xlarge, 4× A10G, NCCL): the swarm
made a correct-but-slow DDP run ~3.6× faster, scaling efficiency 0.242 → 0.866,
in a single round. I ran it with both a free deterministic baseline brain and
real Claude Opus 4.8 via Bedrock — both produced the identical correct + faster
fix. Total Bedrock spend across the whole flagship was ~$1.88.

Everything runs free and offline on CPU (gloo via torchrun) with the rule-based
brain, so you can reproduce the full loop with no cloud setup; the same CLI
targets EC2 GPUs over SSM for the real-hardware path. Trajectories, scaling
curves, and the exact setup are in the repo's docs/flagship.

Repo (5 tasks, 5 graders, 2 backends, 2 brains):
https://github.com/shengyongniu/swarmtrainer

Happy to discuss the credit-assignment / reward design and which distributed
failure modes (FSDP sharding, NCCL timeouts, grad-accum correctness) are worth
adding next.
