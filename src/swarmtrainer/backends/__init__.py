"""Run backends for SwarmTrainer."""

from swarmtrainer.backends.base import RunBackend
from swarmtrainer.backends.local_cpu import LocalCpuBackend

__all__ = ["RunBackend", "LocalCpuBackend", "make_backend"]


def make_backend(kind: str, **kwargs) -> RunBackend:
    """Factory so the CLI / graph can construct a backend by name."""
    kind = (kind or "local_cpu").lower()
    if kind in ("local_cpu", "local", "cpu"):
        return LocalCpuBackend(**{k: v for k, v in kwargs.items() if k in ("master_port", "force_cpu")})
    if kind in ("ec2_ssm", "ec2", "ssm"):
        from swarmtrainer.backends.ec2_ssm import Ec2SsmBackend

        return Ec2SsmBackend(**kwargs)
    raise ValueError(f"unknown backend: {kind!r}")
