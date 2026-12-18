"""Tests for P1i fixes from the live Mt Moon B2F stall (trace #8).

Covers:
* cave maps expose walkable floor tiles as encounter tiles (no tall grass);
* the navigator avoids static pack NPC/object tiles (scientist at (13,11));
* a paused planner task emits the diagnostic once and re-arms instead of
  latching ``stalled`` forever.
"""
from __future__ import annotations

from src.v10.runner import EngineV10
from src.v10.skills import _visible_object_avoid
from src.v10.world import World
from tests.v10_fixtures import FakeWorldDriver, make_mon, make_state

WORLD = World.load()


def test_cave_map_has_walkable_encounter_tiles():
    tiles = WORLD.encounter_tiles("MtMoon_B2F")
    m = WORLD.map("MtMoon_B2F")
    assert m is not None and tiles
    assert not m.grass_tiles(), "cave map has no tall grass"
    warps = {(w.x, w.y) for w in m.warps}
    assert all(m.walkable(x, y) and (x, y) not in warps for x, y in tiles)
    # Tall-grass maps still return exactly their grass tiles.
    r3 = WORLD.map("Route3")
    assert r3 is not None and WORLD.encounter_tiles("Route3") == r3.grass_tiles()


def test_encounter_tiles_empty_for_maps_without_encounters():
    assert WORLD.encounter_tiles("PewterCity_PokemonCenter_1F") == []
    assert WORLD.encounter_tiles("NoSuchMap") == []


def test_object_avoid_includes_static_pack_npcs():
    st = make_state(map_name="MtMoon_B2F", x=14, y=11)
    avoid = _visible_object_avoid(st, WORLD)
    # Pack scientist NPC at (13,11) blocked walking LEFT from (14,11).
    assert (13, 11) in avoid
    assert (14, 11) not in avoid, "own tile must never be avoided"


def test_blocked_tiles_are_avoided():
    st = make_state(map_name="MtMoon_B2F", x=14, y=11)
    WORLD.blocked_tiles["MtMoon_B2F"] = {(13, 7)}
    try:
        avoid = _visible_object_avoid(st, WORLD)
        assert (13, 7) in avoid
    finally:
        WORLD.blocked_tiles.pop("MtMoon_B2F", None)


def test_paused_task_emits_diagnostic_once_and_rearms(monkeypatch):
    state = make_state(map_name="Route3", x=10, y=9, party=[make_mon(level=5)])
    driver = FakeWorldDriver(WORLD, state)
    driver.tick_frames = lambda n=1: None  # type: ignore[attr-defined]

    class FailSkill:
        name = "fail"
        max_steps_budget = 10

        def step(self, ctx):
            from src.v10.skills import SkillOutcome
            return SkillOutcome("failed", "always fails", "fail:x", reason="no_route",
                                required_state="route")

    import src.v10.runner as runner_mod
    monkeypatch.setattr(runner_mod, "build_skill", lambda *a, **k: FailSkill())

    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD)
    results = [eng.tick() for _ in range(40)]
    paused = [r for r in results if r.action_key == "planner:paused"]
    # Paused diagnostic fires at most a few times, never every tick forever,
    # and the engine is not permanently stuck in status "stalled".
    assert len(paused) >= 1
    assert len(paused) <= 5
    assert sum(1 for r in results if r.status == "stalled") < len(results) - 1
    assert not (results[-1].status == "stalled" and results[-1].action_key == "planner:paused")
