"""Tests for V10 warp settling and route-failure handling (trace #6).

Live soak: the runner declared ``warpfail`` on a walkable warp tile while the
game was already fading (ui_screen OTHER_MENU); the next tick changed maps
anyway and the planner re-issued the same challenge task in a permanent
``nav:warpfail`` loop.  Fix: wait out the fade (never fail mid-transition),
type the failure with required_state="route", key the retry budget on the map
rather than the tile, and let the planner skip to the next candidate.
"""
from __future__ import annotations

from src.contracts import GameStateV2
from src.v10.ledger import ProgressLedger
from src.v10.planner import Planner
from src.v10.runner import EngineV10
from src.v10.skills import NavigateSkill, SkillContext
from src.v10.world import World
from tests.test_v10_stalls import ScriptedDriver
from tests.v10_fixtures import make_mon, make_state

WORLD = World.load()


def _route4_warp_state() -> GameStateV2:
    return make_state(map_name="Route4", x=19, y=5)


def _mtmoon_state() -> GameStateV2:
    st = make_state(map_name="MtMoon_1F", x=5, y=6)
    st.map_num = 22
    return st


def test_trigger_warp_succeeds_when_map_changes():
    arrive = _route4_warp_state()
    dest = _mtmoon_state()
    driver = ScriptedDriver([arrive, dest])
    ctx = SkillContext(driver=driver, world=WORLD)
    ctx.state = arrive
    skill = NavigateSkill("MtMoon_1F")
    out = skill._trigger_warp(ctx, "Route4", (19, 5))
    assert out.status == "done" and out.done is True
    assert "warped to MtMoon_1F" in out.detail
    assert driver.taps == []


def test_trigger_warp_reports_transition_instead_of_warpfail_mid_fade():
    arrive = _route4_warp_state()
    fade = make_state(map_name="Route4", x=19, y=5, ui_screen="OTHER_MENU")
    driver = ScriptedDriver([arrive, fade])
    ctx = SkillContext(driver=driver, world=WORLD)
    ctx.state = arrive
    skill = NavigateSkill("MtMoon_1F")
    out = skill._trigger_warp(ctx, "Route4", (19, 5))
    assert out.status == "running"
    assert out.action_key.startswith("nav:warpsettle:")
    assert out.progress is True
    assert driver.taps == [], "no A/UP press during a fade"


def test_trigger_warp_locked_field_reports_transition():
    arrive = _route4_warp_state()
    locked = make_state(map_name="Route4", x=19, y=5)
    locked.field_locked = True
    driver = ScriptedDriver([arrive, locked])
    ctx = SkillContext(driver=driver, world=WORLD)
    ctx.state = arrive
    out = NavigateSkill("MtMoon_1F")._trigger_warp(ctx, "Route4", (19, 5))
    assert out.status == "running" and out.action_key.startswith("nav:warpsettle:")


def test_trigger_warp_fails_typed_route_after_presses():
    arrive = _route4_warp_state()
    driver = ScriptedDriver([arrive])
    ctx = SkillContext(driver=driver, world=WORLD)
    ctx.state = arrive
    skill = NavigateSkill("MtMoon_1F")
    out = skill._trigger_warp(ctx, "Route4", (19, 5))
    assert out.status == "failed"
    assert out.reason == "warp_failed"
    assert out.required_state == "route"
    assert driver.taps == ["A", "UP"]


def test_planner_route_failure_has_no_prerequisite_task():
    p = Planner(WORLD)
    st = make_state(map_name="Route4", x=19, y=5, party=[make_mon(level=24)])
    ledger = ProgressLedger.from_state(st, WORLD, extra={"dex_owned": {8}})
    failure = {"required_state": "route", "reason": "warp_failed", "task": "challenge"}
    assert p.prerequisite_task(st, ledger, failure) is None


def test_runner_keys_route_failure_budget_on_map_not_tile(monkeypatch):
    """A route failure at a different position on the same map must accumulate."""
    import src.v10.runner as runner_mod
    from src.v10.skills import SkillOutcome

    st1 = make_state(map_name="Route4", x=11, y=19, party=[make_mon(level=24)])
    st2 = make_state(map_name="Route4", x=12, y=19, party=[make_mon(level=24)])

    class RouteFailSkill:
        name = "nav"
        max_steps_budget = 50

        def step(self, ctx):
            return SkillOutcome("failed", "warp at (18, 37) did not transition",
                                "nav:warpfail:MtMoon_1F:(18, 37)",
                                reason="warp_failed", required_state="route", state=ctx.state)

    monkeypatch.setattr(runner_mod, "build_skill", lambda *a, **k: RouteFailSkill())
    driver = ScriptedDriver([st1, st2])
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD)

    eng.tick()
    first = next(iter(eng.guard._failures.values()))
    assert first.condition_fp == "map:Route4"
    key = next(iter(eng.guard._failures))
    eng.tick()
    second = eng.guard.failure_for(key)
    assert second is not None
    assert second.condition_fp == "map:Route4"
    assert second.count == first.count + 1, "same-map route failure must accumulate, not reset on movement"
