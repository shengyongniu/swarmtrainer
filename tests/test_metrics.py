"""Unit tests for the metrics stdout protocol."""

from __future__ import annotations

from swarmtrainer.metrics import SENTINEL, format_metrics, parse_metrics


def test_format_metrics_emits_sentinel():
    line = format_metrics({"final_loss": 1.25, "world_size": 2})
    assert line.startswith(SENTINEL)


def test_roundtrip():
    metrics = {
        "final_loss": 1.2345,
        "throughput_samples_per_s": 456.0,
        "dataset_size": 128,
        "samples_seen_per_rank": 64.0,
        "world_size": 2,
        "checkpoint_writers": 1,
    }
    stdout = "some log line\n" + format_metrics(metrics) + "\nmore logs"
    assert parse_metrics(stdout) == metrics


def test_last_occurrence_wins():
    stdout = (
        format_metrics({"final_loss": 9.0})
        + "\n"
        + format_metrics({"final_loss": 1.0})
    )
    assert parse_metrics(stdout)["final_loss"] == 1.0


def test_no_metrics_returns_empty():
    assert parse_metrics("just regular output\nno sentinel here") == {}


def test_ignores_malformed_json():
    stdout = f"{SENTINEL} {{not valid json}}\n" + format_metrics({"final_loss": 2.0})
    assert parse_metrics(stdout) == {"final_loss": 2.0}
