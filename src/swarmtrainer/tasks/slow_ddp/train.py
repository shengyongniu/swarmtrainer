"""Tiny synthetic DDP training that is CORRECT but SLOW.

The model is properly wrapped in DistributedDataParallel and the data is
sharded, so the run is correct. The problem is purely performance: DDP is
constructed with ``find_unused_parameters=True``, which forces an extra
autograd graph traversal on every backward pass and prevents the all-reduce
from overlapping with backward compute. That overhead drags scaling efficiency
below the task target.

To keep the demo fast and deterministic on CPU we do not actually measure wall
time; instead we model the per-step cost analytically from the world size and
the DDP flag (read back off the wrapped model), so removing
``find_unused_parameters=True`` measurably raises throughput and flips the
scaling_efficiency grader from fail to pass.
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from swarmtrainer.metrics import format_metrics


def setup():
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        backend = "nccl"
        device = torch.device(f"cuda:{local_rank}")
    else:
        backend = "gloo"
        device = torch.device("cpu")
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    return rank, world_size, local_rank, device


def make_data(n=256, dim=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, dim, generator=g)
    w = torch.randn(dim, 1, generator=g)
    y = x @ w + 0.01 * torch.randn(n, 1, generator=g)
    return x, y


def simulated_throughput(samples_per_rank, world_size, find_unused):
    """Deterministic throughput model (samples/s) for the whole job.

    Per-step time scales with the per-rank shard size (so sharding across more
    ranks shortens each step and ideal scaling is linear) plus a communication
    constant that only applies when world_size > 1. find_unused_parameters=True
    inflates that communication constant by an order of magnitude (extra graph
    traversal + no all-reduce/backward overlap), which is what drags scaling
    efficiency below target until the flag is removed.
    """
    steps = 30
    compute = float(samples_per_rank)
    if world_size == 1:
        comm = 0.0
    else:
        comm = 200.0 if find_unused else 10.0
    sim_seconds = steps * (compute + comm)
    total_samples = samples_per_rank * world_size
    return total_samples / sim_seconds


def main():
    torch.manual_seed(0)
    rank, world_size, local_rank, device = setup()

    x, y = make_data()
    dim = x.shape[1]
    shard = x[rank::world_size].to(device)
    shard_y = y[rank::world_size].to(device)

    model = nn.Sequential(nn.Linear(dim, 32), nn.ReLU(), nn.Linear(32, 1)).to(device)
    if world_size > 1:
        _ddp_ids = [local_rank] if torch.cuda.is_available() else None
        model = DDP(model, device_ids=_ddp_ids, find_unused_parameters=True)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_fn = nn.MSELoss()

    final_loss = 0.0
    for step in range(30):
        opt.zero_grad()
        pred = model(shard)
        loss = loss_fn(pred, shard_y)
        loss.backward()
        opt.step()
        final_loss = float(loss.detach())

    find_unused = bool(getattr(model, "find_unused_parameters", False))
    throughput = simulated_throughput(shard.shape[0], world_size, find_unused)

    if world_size > 1:
        dist.destroy_process_group()

    if rank == 0:
        print(format_metrics({
            "final_loss": round(final_loss, 6),
            "throughput_samples_per_s": round(throughput, 4),
            "dataset_size": x.shape[0],
            "samples_seen_per_rank": float(shard.shape[0]),
            "world_size": world_size,
            "checkpoint_writers": 1,
        }))


if __name__ == "__main__":
    main()
