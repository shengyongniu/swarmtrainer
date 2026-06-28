"""Unit tests for the deterministic source fixers.

Each fixer must (a) add its expected construct and (b) be idempotent: applying
it twice changes nothing the second time.
"""

from __future__ import annotations

from swarmtrainer import fixes

SAMPLER_SRC = """\
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def main():
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    dataset = TensorDataset(torch.randn(8, 4), torch.randn(8, 1))
    loader = DataLoader(dataset, batch_size=bs, shuffle=True)
    model = nn.Sequential(nn.Linear(4, 1))
"""

DDP_SRC = """\
import torch
import torch.nn as nn


def main():
    model = nn.Sequential(nn.Linear(4, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
"""

CKPT_SRC = """\
import torch


def main():
    rank = 0
    torch.save(model.state_dict(), "ckpt.pt")
"""

THROUGHPUT_SRC = """\
import torch
from torch.nn.parallel import DistributedDataParallel as DDP


def main():
    model = DDP(model, find_unused_parameters=True)
"""


def _idempotent(fixer, src):
    once = fixer(src)
    twice = fixer(once)
    assert once == twice, "fixer is not idempotent"
    return once


def test_add_distributed_sampler():
    out = _idempotent(fixes.add_distributed_sampler, SAMPLER_SRC)
    assert "DistributedSampler(" in out
    assert "sampler=_sampler" in out
    assert "num_replicas=world_size" in out
    assert "rank=rank" in out


def test_add_distributed_sampler_guards_on_existing():
    already = SAMPLER_SRC + "\n_sampler = DistributedSampler(dataset)\n"
    assert fixes.add_distributed_sampler(already) == already


def test_wrap_ddp():
    out = _idempotent(fixes.wrap_ddp, DDP_SRC)
    assert "DistributedDataParallel" in out
    # The wrap is device-aware: GPU/NCCL needs device_ids=[local_rank], CPU/gloo
    # passes device_ids=None.
    assert "DDP(model, device_ids=_ddp_ids)" in out
    assert "_ddp_ids = [local_rank] if torch.cuda.is_available() else None" in out


def test_guard_checkpoint_rank0():
    out = _idempotent(fixes.guard_checkpoint_rank0, CKPT_SRC)
    assert "if rank == 0:" in out
    assert "torch.save" in out
    save_line = [l for l in out.splitlines() if "torch.save" in l][0]
    assert save_line.startswith("        ")


def test_improve_throughput():
    out = _idempotent(fixes.improve_throughput, THROUGHPUT_SRC)
    assert "find_unused_parameters=True" not in out
    assert "DDP(model)" in out


def test_apply_fix_for_dispatch():
    out = fixes.apply_fix_for("loss_matches_reference", DDP_SRC)
    assert "DistributedDataParallel" in out
    assert fixes.apply_fix_for("unknown_grader", DDP_SRC) == DDP_SRC
