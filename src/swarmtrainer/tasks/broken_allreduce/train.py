"""Tiny synthetic DDP training with BROKEN gradient all-reduce.

The data is sharded across ranks (each rank trains on a disjoint half), but the
model is never wrapped in DistributedDataParallel, so gradients are never
all-reduced. Each rank therefore descends on its own shard only and rank 0's
final loss diverges from the single-process reference (which sees all data).

Wrapping the model in DDP averages the per-shard gradients every backward pass,
reproducing the single-process full-batch gradient, so the loss converges back
to the reference.
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist
import torch.nn as nn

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


def make_data(n=128, dim=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, dim, generator=g)
    w = torch.randn(dim, 1, generator=g)
    y = x @ w + 0.01 * torch.randn(n, 1, generator=g)
    return x, y


def main():
    torch.manual_seed(0)
    rank, world_size, local_rank, device = setup()

    x, y = make_data()
    dim = x.shape[1]
    # Disjoint shard per rank (full-batch gradient descent within the shard).
    shard = x[rank::world_size].to(device)
    shard_y = y[rank::world_size].to(device)

    model = nn.Sequential(nn.Linear(dim, 32), nn.ReLU(), nn.Linear(32, 1)).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_fn = nn.MSELoss()

    final_loss = 0.0
    for step in range(40):
        opt.zero_grad()
        pred = model(shard)
        loss = loss_fn(pred, shard_y)
        loss.backward()
        opt.step()
        final_loss = float(loss.detach())

    # Report the loss over the FULL dataset so it is comparable to the
    # single-process reference regardless of sharding.
    with torch.no_grad():
        full_loss = float(loss_fn(model(x.to(device)), y.to(device)))

    if world_size > 1:
        dist.destroy_process_group()

    if rank == 0:
        print(format_metrics({
            "final_loss": round(full_loss, 6),
            "throughput_samples_per_s": float(shard.shape[0] * 40),
            "dataset_size": x.shape[0],
            "samples_seen_per_rank": float(shard.shape[0]),
            "world_size": world_size,
            "checkpoint_writers": 1,
        }))


if __name__ == "__main__":
    main()
