"""V10 commander wiring: local model chooses every order; code only executes.

Covers:
- model pick overrides the deterministic priority chooser (engine starts the
  model's chosen candidate, not the priority-first one),
- plan patches apply and rejected patches are fed back as digest notes,
- failed/stale decisions hold the last committed order if still live, else wait
  visibly (never a silent deterministic fallback),
- macro tracker attempts recorded on task end and gated candidates excluded,
- threaded mode: one background worker stages a proposal the engine commits.
"""
from __future__ import annotations

import pytest

from src.v10.commander import Proposal
from src.v10.ledger import ProgressLedger
from src.v10.memory import ModelMemory
from src.v10.runner import EngineV10
from src.v10.world import World
from tests.v10_fixtures import FakeWorldDriver, make_mon, make_state

WORLD = World.load()


class FakeCommander:
    def __init__(self, pick, fail: str = "", patch=None):
        self.pick = pick
        self.fail = fail
        self.patch = patch or {}
        self.calls = []

    def propose(self, digest, context_version=None):
        self.calls.append({"digest": digest, "context_version": context_version})
        if self.fail:
            return Proposal(ok=False, error=self.fail, context_version=context_version or 0,
                            model="fake", latency_ms=3)
        order = self.pick(digest) if callable(self.pick) else self.pick
        return Proposal(order=order or "", why="test reasoning", team="balanced team note",
                        loss_review="loss noted" if digest.get("loss_review_needed") else "",
                        memory_patch=dict(self.patch), ok=True,
                        context_version=context_version or 0, model="fake", latency_ms=4)


def _engine(cmd=None, **kw):
    state = make_state(map_name="Route3", x=10, y=9,
                       party=[make_mon(hp=68, max_hp=68, pp=[23, 30, 30, 40])])
    driver = FakeWorldDriver(WORLD, state)
    mem = kw.pop("memory", ModelMemory())
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD,
                    commander=cmd, memory=mem, commander_threaded=kw.pop("threaded", False),
                    commander_wait_sec=kw.pop("wait_sec", 1.0), **kw)
    return eng, driver


def _keys(digest):
    return [c["key"] for c in digest.get("candidates", [])]


def test_commander_pick_overrides_priority_and_sets_state():
    cmd = FakeCommander(lambda d: [k for k in _keys(d) if k.startswith("explore")][0])
    eng, _ = _engine(cmd)
    res = eng.tick()
    assert eng.active_task is not None
    assert eng.active_task.key.startswith("explore")
    assert eng.commander_state["order"] == eng.active_task.key
    assert eng.commander_state["why"] == "test reasoning"
    assert eng.commander_state["ok"] is True and eng.commander_state["held"] is False
    assert cmd.calls and cmd.calls[0]["context_version"] == 0
    assert res.status in ("running", "ok", "progress", "idle", "blocked", "stalled")


def test_commander_patch_applied_and_rejected_patch_fed_back():
    cmd = FakeCommander(lambda d: _keys(d)[0],
                        patch={"goal_focus": "complete_pokedex"})
    eng, _ = _engine(cmd)
    eng.tick()
    assert eng.memory.goal_focus == "complete_pokedex"
    assert eng.memory.plan_version >= 1
    assert eng.commander_state["patch_applied"] is True
    assert not eng.commander_state["patch_errors"]

    # A rejected patch must not change the plan and must be visible next digest.
    bad_goal = "x" * 80  # over the 64-char limit -> rejected
    c2 = FakeCommander(lambda d: _keys(d)[0], patch={"goal_focus": bad_goal})
    eng2, _ = _engine(c2)
    eng2.tick()
    assert eng2.memory.goal_focus != bad_goal
    assert eng2.commander_state["patch_errors"]
    eng2._drop_task("done", fail=False)  # end the task -> next decision
    eng2.tick()
    assert any("memory_patch rejected" in str(n)
               for n in (c2.calls[-1]["digest"].get("notes") or []))


def test_commander_failure_holds_last_order_then_waits_visible():
    cmd = FakeCommander(lambda d: [k for k in _keys(d) if k.startswith("explore")][0])
    eng, _ = _engine(cmd)
    eng.tick()
    first_key = eng.active_task.key
    eng._drop_task("done", fail=False)
    cmd.fail = "timeout talking to model"
    res = eng.tick()
    # still a live candidate -> hold the last committed order
    assert eng.active_task is not None
    assert eng.active_task.key == first_key
    assert eng.commander_state["held"] is True
    assert "timeout" in eng.commander_state["error"]
    assert res.action_key != "commander:wait"

    # no last committed live order -> wait visibly, no deterministic fallback
    eng2, _ = _engine(FakeCommander(lambda d: _keys(d)[0], fail="regex schema failure"))
    eng2._last_committed_key = "no:such:key"
    res2 = eng2.tick()
    assert eng2.active_task is None
    assert res2.action_key == "commander:wait"
    assert "commander waiting" in res2.detail


def test_macro_attempt_recorded_and_gated_candidate_excluded():
    cmd = FakeCommander(lambda d: _keys(d)[0])
    eng, _ = _engine(cmd)
    eng.tick()
    key = eng.active_task.key
    eng._drop_task("stuck:same", fail=True, failure_reason="repeated_action")
    macro = eng.memory.macro.get(key) if hasattr(eng.memory, "macro") else None
    assert macro is not None
    attempts = macro.get("attempts", 0) if isinstance(macro, dict) else getattr(macro, "attempts", 0)
    assert attempts >= 1

    # Drive the macro tracker to the gate threshold with a stable ledger signature.
    led = ProgressLedger.from_state(eng.driver.decoder.read_state(), WORLD, extra={})
    mem = ModelMemory()
    for _ in range(6):
        mem.record_attempt(key, led, 10, outcome="failed", reason="no progress")
    assert mem.macro_gate(key, led, 20), "macro gate must trigger after repeated no-progress attempts"
    eng.memory = mem
    cands, blocked = eng._build_decision_candidates(eng.driver.decoder.read_state(), led, "fp")
    assert key not in [c.key for c in cands]
    assert key in blocked


def test_threaded_commander_engine_commits_staged_proposal():
    cmd = FakeCommander(lambda d: _keys(d)[0])
    eng, _ = _engine(cmd, threaded=True, wait_sec=5.0)
    eng.start_commander()
    try:
        eng.tick()
        assert eng.active_task is not None
        assert eng.commander_state["order"] == eng.active_task.key
        assert cmd.calls, "background worker must have called the model"
    finally:
        eng.stop_commander()
