"""Tests for the V10 Commander model-decision layer (fake model, no network)."""
from __future__ import annotations

import json

from src.v10.commander import (
    Commander, Proposal, build_commander_schema, candidate_keys, decision_line,
)


def _digest(**kw):
    d = {
        "step": 120,
        "context_version": 7,
        "facts": {"map": "PewterCity", "pos": [10, 20], "party": [], "badges": []},
        "goals": {"all_gym_badges": {"done": False, "progress": "0/8"}},
        "plan": {"goal_focus": "all_gym_badges", "team_plan": {}, "lessons": []},
        "candidates": [
            {"key": "train(level_target=14,trainer=BROCK)", "label": "Train for Brock", "kind": "train"},
            {"key": "explore(map=ViridianForest)", "label": "Explore forest", "kind": "explore"},
        ],
        "current": {"order": "", "status": "", "age_steps": 0},
        "outcomes": [{"step": 118, "event": "task_end", "detail": "Brock lost", "outcome": "failed"}],
        "macro_progress": [{"task_key": "challenge(BROCK)", "attempts": 2, "no_progress": 2,
                            "gate": "cooldown until step 160"}],
        "loss_review_needed": True,
    }
    d.update(kw)
    return d


def _model_reply(order="train(level_target=14,trainer=BROCK)", **over):
    out = {
        "order": order,
        "why": "Party is underleveled for Brock; train first.",
        "team": "Wartortle lead; catch a Grass type.",
        "loss_review": "Brock's Onix outlevels the party; train to 14 first.",
        "memory_patch": {
            "goal_focus": "all_gym_badges",
            "team_plan": {"summary": "Water lead + Grass backup", "lead_slot": 1,
                          "targets": [{"species_id": 1, "role": "grass attacker"}]},
            "lessons_add": [{"text": "Train to 14 before Brock", "evidence_step": 118,
                             "bind_kind": "badge", "bind_value": "0", "ttl_steps": 200}],
            "lessons_remove": [],
        },
    }
    out.update(over)
    return out


def test_candidate_keys_accept_dicts_and_objects():
    class T:
        key = "k2"
    d = _digest(candidates=[{"key": "k1"}, T()])
    assert candidate_keys(d) == ["k1", "k2"]


def test_schema_enum_is_live_candidate_keys_and_strict():
    d = _digest()
    schema = build_commander_schema(d)
    assert schema["properties"]["order"]["enum"] == [
        "train(level_target=14,trainer=BROCK)", "explore(map=ViridianForest)"
    ]
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["order", "why", "team", "loss_review", "memory_patch"]
    mp = schema["properties"]["memory_patch"]
    assert mp["additionalProperties"] is False
    assert set(mp["properties"]) == {"goal_focus", "team_plan", "lessons_add", "lessons_remove"}
    assert mp["properties"]["goal_focus"] == {"type": "string", "maxLength": 64}


def test_propose_valid_decision_and_static_prompt():
    seen = []

    def llm(**kw):
        seen.append(kw)
        return _model_reply()

    c = Commander(llm=llm, model="qwen4-35b-a3b")
    d = _digest()
    p = c.propose(d)
    assert isinstance(p, Proposal) and p.ok, p.error
    assert p.order == "train(level_target=14,trainer=BROCK)"
    assert p.why.startswith("Party is underleveled")
    assert p.team.startswith("Wartortle lead")
    assert p.loss_review.startswith("Brock's Onix")
    assert p.memory_patch["goal_focus"] == "all_gym_badges"
    assert p.context_version == 7
    assert len(seen) == 1
    assert seen[0]["role"] == "commander"
    assert seen[0]["user_payload"] is d
    assert seen[0]["model"] == "qwen4-35b-a3b"
    # System prefix does not embed volatile facts/outcomes.
    assert "PewterCity" not in seen[0]["system_prompt"]
    assert "Brock lost" not in seen[0]["system_prompt"]
    # Two calls with different volatile facts/outcomes use byte-identical system prefix.
    seen.clear()
    c.propose(_digest(step=121, outcomes=[]))
    c.propose(_digest(step=122, facts={"map": "ViridianForest", "pos": [1, 2]}, outcomes=[]))
    assert len(seen) == 2
    assert seen[0]["system_prompt"] == seen[1]["system_prompt"]
    assert "ViridianForest" not in seen[1]["system_prompt"]


def test_propose_rejects_order_not_in_candidates():
    def llm(**kw):
        return _model_reply(order="invented(order)")

    p = Commander(llm=llm).propose(_digest())
    assert p.ok is False
    assert "not in live candidates" in p.error
    assert p.order == "invented(order)"


def test_propose_no_candidates_does_not_call_model():
    called = []
    def llm(**kw):
        called.append(kw)
        return _model_reply()

    d = _digest(candidates=[])
    p = Commander(llm=llm).propose(d)
    assert p.ok is False and "no candidate" in p.error
    assert called == []


def test_propose_handles_transport_error_structurally():
    def llm(**kw):
        return {"ok": False, "data": {}, "error": "timeout", "latency_ms": 5000}

    p = Commander(llm=llm).propose(_digest())
    assert p.ok is False and "timeout" in p.error
    assert p.latency_ms == 5000
    assert p.order == ""


def test_propose_handles_exception():
    def llm(**kw):
        raise RuntimeError("connection refused")

    p = Commander(llm=llm).propose(_digest())
    assert p.ok is False and "connection refused" in p.error


def test_propose_normalizes_fields_and_patch():
    def llm(**kw):
        return _model_reply(
            why="  " + ("x" * 500) + "\n",
            team=None,
            loss_review=" ",
            memory_patch="not-a-dict",
        )

    p = Commander(llm=llm).propose(_digest(), context_version=99)
    assert p.ok is True
    assert len(p.why) == 200
    assert p.team == ""
    assert p.loss_review == ""
    assert p.memory_patch == {}
    assert p.context_version == 99


def test_propose_drops_oversize_patch():
    def llm(**kw):
        return _model_reply(memory_patch={"goal_focus": "all_gym_badges",
                                           "team_plan": {"summary": "y" * 3990}})

    p = Commander(llm=llm).propose(_digest())
    assert p.ok is True and p.memory_patch == {}


def test_propose_plain_call_result_object():
    class Res:
        ok = True
        data = _model_reply()
        error = ""
        latency_ms = 123
        raw_text = "{}"
        model = "qwen4-35b-a3b"

    p = Commander(llm=lambda **kw: Res()).propose(_digest())
    assert p.ok and p.latency_ms == 123 and p.model == "qwen4-35b-a3b"


def test_decision_line_format():
    p = Proposal(order="train(x)", why="need levels", team="water lead",
                 loss_review="", ok=True)
    line = decision_line(p)
    assert line == "[v10 commander] chose train(x) | why: need levels | team: water lead"


def test_decision_line_shows_error():
    p = Proposal(order="", why="", ok=False, error="timeout")
    assert "err: timeout" in decision_line(p)
