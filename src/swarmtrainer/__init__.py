"""SwarmTrainer: a recursive multi-agent system that makes PyTorch
distributed-training code correct and fast."""

from __future__ import annotations

__version__ = "0.1.0"

from swarmtrainer.graph import Swarm, run_task

__all__ = ["Swarm", "run_task", "__version__"]
