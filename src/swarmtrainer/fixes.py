"""Deterministic code fixers used by the rule-based baseline Coder.

The LLM Coder rewrites whole files; the baseline instead applies these small,
targeted source transforms so the loop can be exercised end to end with no
cloud dependency. They are intentionally simple string/regex transforms keyed
to the bundled tasks -- not a general-purpose code editor.
"""

from __future__ import annotations

import re


def add_distributed_sampler(src: str) -> str:
    """Insert a DistributedSampler and wire it into the DataLoader."""
    if "DistributedSampler(" in src:
        return src
    src = _ensure_import(src, "from torch.utils.data.distributed import DistributedSampler")
    # Replace a plain DataLoader(dataset, ...) with a sampler-backed one.
    pattern = re.compile(
        r"(\w+)\s*=\s*DataLoader\(\s*([\w\.]+)\s*,\s*batch_size\s*=\s*([\w\.]+)\s*,\s*shuffle\s*=\s*True\s*\)"
    )

    def repl(m: re.Match) -> str:
        loader, ds, bs = m.group(1), m.group(2), m.group(3)
        return (
            f"_sampler = DistributedSampler({ds}, num_replicas=world_size, rank=rank, shuffle=True)\n"
            f"    {loader} = DataLoader({ds}, batch_size={bs}, sampler=_sampler)"
        )

    new = pattern.sub(repl, src)
    return new


def wrap_ddp(src: str) -> str:
    """Wrap the model in DistributedDataParallel so grads are all-reduced.

    The wrap is device-aware: on the NCCL/GPU path DDP needs
    ``device_ids=[local_rank]`` (the model already lives on ``cuda:local_rank``);
    on the gloo/CPU path ``device_ids`` must be omitted.
    """
    if "DistributedDataParallel(" in src or "DDP(" in src:
        return src
    src = _ensure_import(src, "from torch.nn.parallel import DistributedDataParallel as DDP")
    # Find `model = SomeModel(...)` and wrap the next use.
    pattern = re.compile(r"^(\s*)model\s*=\s*(.+)$", re.MULTILINE)
    m = pattern.search(src)
    if not m:
        return src
    indent, rhs = m.group(1), m.group(2)
    wrap = (
        f"{indent}_ddp_ids = [local_rank] if torch.cuda.is_available() else None\n"
        f"{indent}model = DDP(model, device_ids=_ddp_ids)"
    )
    replacement = f"{indent}model = {rhs}\n{wrap}"
    return src[: m.start()] + replacement + src[m.end():]


def guard_checkpoint_rank0(src: str) -> str:
    """Guard torch.save(...) so only global rank 0 writes."""
    if re.search(r"if\s+rank\s*==\s*0\s*:\s*\n\s*torch\.save", src):
        return src
    pattern = re.compile(r"^(\s*)torch\.save\((.+)\)\s*$", re.MULTILINE)

    def repl(m: re.Match) -> str:
        indent, args = m.group(1), m.group(2)
        return f"{indent}if rank == 0:\n{indent}    torch.save({args})"

    return pattern.sub(repl, src, count=1)


def improve_throughput(src: str) -> str:
    """Remove find_unused_parameters=True, which serialises the backward pass."""
    src = src.replace(", find_unused_parameters=True", "")
    src = src.replace("find_unused_parameters=True", "find_unused_parameters=False")
    return src


def _ensure_import(src: str, import_line: str) -> str:
    if import_line in src:
        return src
    lines = src.splitlines()
    # Insert after the last top-level import for tidiness.
    last_import = 0
    for i, line in enumerate(lines):
        if line.startswith("import ") or line.startswith("from "):
            last_import = i
    lines.insert(last_import + 1, import_line)
    return "\n".join(lines) + ("\n" if src.endswith("\n") else "")


FIXERS = {
    "shards_data": add_distributed_sampler,
    "loss_matches_reference": wrap_ddp,
    "rank_aware_checkpoint": guard_checkpoint_rank0,
    "scaling_efficiency": improve_throughput,
}


def apply_fix_for(grader_name: str, src: str) -> str:
    fixer = FIXERS.get(grader_name)
    return fixer(src) if fixer else src
