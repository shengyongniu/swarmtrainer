"""Tiny synthetic DDP training with an UNGUARDED checkpoint write.

Every rank calls torch.save at the end, each to a rank-unique path, so N
checkpoint files appear on disk (checkpoint_writers == world_size). The fix is
to guard the save with `if rank == 0:` so only rank 0 persists the model and
exactly one checkpoint is written.

We count writers by all-reducing a per-rank "did I save" flag, which is set
only inside the save block, so guarding the save also corrects the count.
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


def count_writers(wrote_flag, world_size, device=None):
    t = torch.tensor([float(wrote_flag)], device=device)
    if world_size > 1:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return int(t.item())


def main():
    torch.manual_seed(0)
    rank, world_size, local_rank, device = setup()

    x, y = make_data()
    x, y = x.to(device), y.to(device)
    dim = x.shape[1]

    ckpt_path = os.path.join(os.getcwd(), f"checkpoint_rank{rank}.pt")
    # Clear any checkpoint left by a previous round so the writer count
    # reflects only this run's saves.
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    model = nn.Sequential(nn.Linear(dim, 32), nn.ReLU(), nn.Linear(32, 1)).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_fn = nn.MSELoss()

    final_loss = 0.0
    for step in range(30):
        opt.zero_grad()
        pred = model(x)
        loss = loss_fn(pred, y)
        loss.backward()
        opt.step()
        final_loss = float(loss.detach())

    torch.save(model.state_dict(), ckpt_path)

    wrote = 1 if os.path.exists(ckpt_path) else 0
    writers = count_writers(wrote, world_size, device)

    if world_size > 1:
        dist.destroy_process_group()

    if rank == 0:
        print(format_metrics({
            "final_loss": round(final_loss, 6),
            "throughput_samples_per_s": float(x.shape[0] * 30),
            "dataset_size": x.shape[0],
            "samples_seen_per_rank": float(x.shape[0]),
            "world_size": world_size,
            "checkpoint_writers": writers,
        }))


if __name__ == "__main__":
    main()
