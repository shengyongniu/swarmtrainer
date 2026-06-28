"""Tiny synthetic DDP training script with a MISSING DistributedSampler.

Every rank builds the same DataLoader without a DistributedSampler, so each
rank iterates the entire dataset (samples_seen_per_rank ~= dataset_size). The
fix is to shard the data with a DistributedSampler so each rank sees a disjoint
slice (samples_seen_per_rank ~= dataset_size / world_size).
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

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


def make_dataset(n=256, dim=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, dim, generator=g)
    w = torch.randn(dim, 1, generator=g)
    y = x @ w + 0.01 * torch.randn(n, 1, generator=g)
    return TensorDataset(x, y)


def main():
    torch.manual_seed(0)
    rank, world_size, local_rank, device = setup()

    dataset = make_dataset()
    dim = dataset.tensors[0].shape[1]
    bs = 32
    loader = DataLoader(dataset, batch_size=bs, shuffle=True)

    model = nn.Sequential(nn.Linear(dim, 32), nn.ReLU(), nn.Linear(32, 1)).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    loss_fn = nn.MSELoss()

    seen = 0
    final_loss = 0.0
    for epoch in range(3):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            seen += xb.shape[0]
            final_loss = float(loss.detach())

    samples_seen_per_rank = seen / 3

    if world_size > 1:
        dist.destroy_process_group()

    if rank == 0:
        print(format_metrics({
            "final_loss": round(final_loss, 6),
            "throughput_samples_per_s": float(seen),
            "dataset_size": len(dataset),
            "samples_seen_per_rank": samples_seen_per_rank,
            "world_size": world_size,
            "checkpoint_writers": 1,
        }))


if __name__ == "__main__":
    main()
