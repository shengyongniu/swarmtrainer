"""Metrics protocol shared between training scripts and the run backends.

Training scripts (rank 0 only) print a single line:

    SWARMTRAINER_METRICS {"final_loss": 1.23, "throughput_samples_per_s": 456, ...}

The backend scans stdout for that sentinel and parses the JSON. Keeping it a
plain stdout line means it works identically over a local subprocess and over
EC2 SSM / CloudWatch logs, with no extra files to ship back.
"""

from __future__ import annotations

import json
from typing import Any

SENTINEL = "SWARMTRAINER_METRICS"


def format_metrics(metrics: dict[str, Any]) -> str:
    """Render a metrics line for a training script to print on rank 0."""
    return f"{SENTINEL} {json.dumps(metrics, separators=(',', ':'))}"


def parse_metrics(stdout: str) -> dict[str, Any]:
    """Extract the last metrics payload from a run's stdout.

    Returns {} if no metrics line was emitted (e.g. the script crashed).
    The last occurrence wins so a script may emit progress lines and a final.
    """
    result: dict[str, Any] = {}
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith(SENTINEL):
            continue
        payload = line[len(SENTINEL):].strip()
        try:
            parsed = json.loads(payload)
            if isinstance(parsed, dict):
                result = parsed
        except json.JSONDecodeError:
            continue
    return result
