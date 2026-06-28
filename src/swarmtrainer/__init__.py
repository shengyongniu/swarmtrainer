"""SwarmTrainer: a recursive multi-agent system that makes PyTorch
distributed-training code correct and fast."""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["Swarm", "run_task", "__version__"]


def __getattr__(name: str):
    # Lazily expose the graph entrypoints so that importing a leaf module like
    # `swarmtrainer.metrics` (which the training scripts do, and which ships to
    # the GPU box where langgraph is NOT installed) does not eagerly drag in
    # langgraph / the whole agent stack.
    if name in ("Swarm", "run_task"):
        from swarmtrainer.graph import Swarm, run_task

        return {"Swarm": Swarm, "run_task": run_task}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
