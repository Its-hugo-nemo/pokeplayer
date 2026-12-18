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
    # Closed-loop warp trigger tries A and all four directions before giving
    # up, then retries each direction with a real walking hold (a 5-frame tap on
    # a new facing only turns; it does not step — p1m).
    assert driver.taps[:5] == ["A", "DOWN", "UP", "LEFT", "RIGHT"]
    assert sorted(driver.taps[5:]) == ["DOWN", "LEFT", "RIGHT", "UP"]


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


def test_trigger_warp_walks_stairs_on_the_staircase_direction():
    """FRLG stairs warp on the staircase direction (e.g. DOWN), not A/UP.

    Live fresh-start probe: PalletTown_PlayersHouse_2F stairs at (10,3)... (10,2)
    stand-on the tile with A + UP do nothing; DOWN changes map to 1F.  The
    closed-loop trigger must try each direction and accept the one that works.
    """
    from copy import copy
    from types import SimpleNamespace

    arrive = make_state(map_name="PalletTown_PlayersHouse_2F", x=10, y=2)
    dest = copy(arrive)
    dest.map_name = "PalletTown_PlayersHouse_1F"
    dest.map_num = arrive.map_num + 1
    dest.x, dest.y = 10, 2

    class _StairDriver:
        def __init__(self):
            self.st = arrive
            self.taps = []
            self.decoder = SimpleNamespace(read_state=lambda: self.st)

        def wait_until(self, predicate, max_frames=90, poll_every_frames=1):
            return bool(predicate(self.st)), self.st

        def tap_button(self, btn, predicate=None, max_frames=90):
            self.taps.append(btn)
            if btn == "DOWN":
                self.st = dest
            return (bool(predicate(self.st)) if predicate else True), self.st

        def _advance_one_frame(self):
            return None

    drv = _StairDriver()
    ctx = SkillContext(driver=drv, world=WORLD)
    ctx.state = arrive
    out = NavigateSkill("PalletTown_PlayersHouse_1F")._trigger_warp(ctx, "PalletTown_PlayersHouse_2F", (10, 2))
    assert out.status != "failed", out.detail
    assert "warped to PalletTown_PlayersHouse_1F" in out.detail
    assert drv.taps == ["A", "DOWN"]


def test_trigger_warp_steps_to_neighbouring_warp_tile_and_warpes():
    """PlayersHouse_1F lists warps at both (5,8) and (4,8).

    (5,8) is plain floor (all presses blocked / no transition); pressing LEFT lands
    on (4,8), the real exit mat — the trigger must try the neighbouring warp tile
    instead of returning to nav for a (5,8) ping-pong.
    """
    from copy import copy
    from types import SimpleNamespace

    arrive = make_state(map_name="PalletTown_PlayersHouse_1F", x=5, y=8)
    dest = copy(arrive)
    dest.map_name = "PalletTown"
    dest.map_num = arrive.map_num + 1

    class _HomeExitDriver:
        def __init__(self):
            self.st = arrive
            self.taps = []
            self.decoder = SimpleNamespace(read_state=lambda: self.st)

        def wait_until(self, predicate, max_frames=90, poll_every_frames=1):
            return bool(predicate(self.st)), self.st

        def tap_button(self, btn, predicate=None, max_frames=90):
            self.taps.append(btn)
            if btn == "LEFT" and (self.st.x, self.st.y) == (5, 8):
                self.st = copy(self.st)
                self.st.x = 4
            elif btn == "DOWN" and (self.st.x, self.st.y) == (4, 8):
                self.st = dest
            return (bool(predicate(self.st)) if predicate else True), self.st

        def _advance_one_frame(self):
            return None

    drv = _HomeExitDriver()
    ctx = SkillContext(driver=drv, world=WORLD)
    ctx.state = arrive
    out = NavigateSkill("PalletTown")._trigger_warp(ctx, "PalletTown_PlayersHouse_1F", (5, 8))
    assert out.status != "failed", out.detail
    assert "warped to PalletTown" in out.detail
