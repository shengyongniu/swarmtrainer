"""Run backends: where a training script actually executes.

The Infra agent talks to one of these through a single `RunBackend.run()`
interface, so the entire multi-agent loop is identical whether it runs on a
local CPU (gloo, fake multi-GPU) or on a warm EC2 g5.12xlarge over SSM.
"""

from __future__ import annotations

import abc

from swarmtrainer.schema import RunRequest, RunResult


class RunBackend(abc.ABC):
    """Abstract execution backend."""

    name: str = "base"

    @abc.abstractmethod
    def run(self, request: RunRequest) -> RunResult:
        """Execute a training run and return parsed results."""
        raise NotImplementedError

    def healthcheck(self) -> tuple[bool, str]:
        """Return (ok, detail). Override for backends that need connectivity."""
        return True, "ok"
