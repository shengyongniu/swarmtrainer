"""Unit tests for the deterministic RuleBasedBrain JSON routing."""

from __future__ import annotations

import json

from swarmtrainer.brain import RuleBasedBrain, make_brain


def _call(agent, **ctx):
    brain = RuleBasedBrain()
    ctx["agent"] = agent
    return json.loads(brain.complete("sys", json.dumps(ctx)))


def test_planner_routes_failing_grader_to_action():
    out = _call("planner", task_id="missing_sampler", entrypoint="train.py",
                failing_graders=["shards_data"])
    assert "DistributedSampler" in out["action"]
    assert out["done"] is False
    assert out["target_file"] == "train.py"


def test_planner_done_when_nothing_failing():
    out = _call("planner", task_id="t", failing_graders=[])
    assert out["done"] is True


def test_planner_maps_each_known_grader():
    expected = {
        "shards_data": "DistributedSampler",
        "loss_matches_reference": "DistributedDataParallel",
        "rank_aware_checkpoint": "rank==0",
        "scaling_efficiency": "throughput",
    }
    for grader, needle in expected.items():
        out = _call("planner", task_id="t", failing_graders=[grader])
        assert needle in out["action"] or needle in out["instructions"]


def test_critic_attributes_success_to_coder():
    out = _call("critic", passed=True, failing_graders=[])
    assert out["responsible"] == "coder"
    assert out["scores"]["coder"] == 1.0


def test_critic_blames_infra_on_crash():
    out = _call("critic", passed=False, failing_graders=["runs_clean"])
    assert out["responsible"] == "infra"


def test_critic_blames_coder_on_logic_failure():
    out = _call("critic", passed=False, failing_graders=["loss_matches_reference"])
    assert out["responsible"] == "coder"
    assert out["scores"]["coder"] < 0


def test_make_brain_aliases():
    assert make_brain("rule_based").name == "rule_based"
    assert make_brain("baseline").name == "rule_based"


def test_make_brain_bedrock_defaults_to_opus():
    from swarmtrainer.brain import DEFAULT_BEDROCK_MODEL_ID

    assert "opus" in DEFAULT_BEDROCK_MODEL_ID
    br = make_brain("bedrock")
    assert br.name == "bedrock"
    assert br.model_id == DEFAULT_BEDROCK_MODEL_ID


def test_make_brain_bedrock_model_id_override():
    br = make_brain("bedrock", model_id="us.anthropic.claude-test-v1:0")
    assert br.model_id == "us.anthropic.claude-test-v1:0"
