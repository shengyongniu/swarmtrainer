"""A CORRECT single-process training script being launched under DDP.

Nothing here is distributed-aware: it builds a plain shuffled DataLoader and an
unwrapped model, exactly as one would for a single process. Run single-process
(the reference) it is perfectly correct. Launched with world_size > 1 it breaks
two ways at once:

  * no DistributedSampler -> every rank iterates the full dataset
    (samples_seen_per_rank ~= dataset_size), so work is duplicated; and
  * no DistributedDataParallel -> gradients are never all-reduced, so each rank
    optimizes on its own and the final loss drifts from the reference.

The fix is to shard with a DistributedSampler AND wrap the model in DDP. The
loop trains to convergence so that, once both fixes are in, the distributed
final loss matches the single-process reference within tolerance.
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


def make_dataset(n=64, dim=16, seed=0):
    """A single linear population with enough noise that one shard alone
    over-fits.

    Single-process training over all n points recovers the underlying linear
    map. Under a DistributedSampler each rank trains on only n/world_size noisy
    points; without all-reduced gradients each rank over-fits its own shard and
    rank 0's full-dataset loss diverges sharply from the reference. Wrapping in
    DDP averages the per-shard gradients (reproducing the full-batch gradient)
    and recovers the single-process fit.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, dim, generator=g)
    w = torch.randn(dim, 1, generator=g)
    y = x @ w + 0.05 * torch.randn(n, 1, generator=g)
    return TensorDataset(x, y)


def main():
    torch.manual_seed(0)
    rank, world_size, local_rank, device = setup()

    dataset = make_dataset()
    dim = dataset.tensors[0].shape[1]
    bs = 8
    loader = DataLoader(dataset, batch_size=bs, shuffle=True)

    model = nn.Sequential(nn.Linear(dim, 32), nn.ReLU(), nn.Linear(32, 1)).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    loss_fn = nn.MSELoss()

    seen = 0
    epochs = 25
    for epoch in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            seen += xb.shape[0]

    samples_seen_per_rank = seen / epochs

    # Report loss over the FULL dataset so it is comparable to the
    # single-process reference regardless of sharding.
    eval_model = model.module if hasattr(model, "module") else model
    with torch.no_grad():
        full_x, full_y = dataset.tensors
        full_loss = float(loss_fn(eval_model(full_x.to(device)), full_y.to(device)))

    if world_size > 1:
        dist.destroy_process_group()

    if rank == 0:
        print(format_metrics({
            "final_loss": round(full_loss, 6),
            "throughput_samples_per_s": float(seen),
            "dataset_size": len(dataset),
            "samples_seen_per_rank": samples_seen_per_rank,
            "world_size": world_size,
            "checkpoint_writers": 1,
        }))


if __name__ == "__main__":
    main()
