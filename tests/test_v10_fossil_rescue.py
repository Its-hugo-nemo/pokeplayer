"""Mt Moon B2F fossil chamber: live fossil objects block the only corridor out.

The static pack keeps the two fossils in the object list, not the collision grid, so
paths plan through their tiles; walks return BLOCKED and note_blocked() poisons the
corridor, which disconnects the chamber in the region graph (`no static route`). The
game's real mechanic is to face a fossil and take it (A through the "Do you want the
HELIX FOSSIL?" prompt) — the object then disappears from RAM and its tile opens.
"""

from __future__ import annotations

from types import SimpleNamespace

from src.menu_fsms import MenuResult
from src.v10.loopguard import LoopGuard
from src.v10.skills import (
    NavigateSkill,
    SkillContext,
    _take_visible_fossil,
    _visible_object_avoid,
)
from src.v10.world import World
from tests.v10_fixtures import FakeWorldDriver, make_state

WORLD = World.load()


def _fossil(x: int, y: int):
    return SimpleNamespace(x=x, y=y, kind="fossil", script="")


class FossilDriver(FakeWorldDriver):
    """FakeWorldDriver that removes a fossil object after N A presses facing it."""

    def __init__(self, world, state, *, taps_to_take: int = 3):
        super().__init__(world, state)
        self.taps = 0
        self.taps_to_take = taps_to_take

    def tap_button(self, button, predicate=None, max_frames=90, **_k):
        ok, st = super().tap_button(button, predicate=predicate, max_frames=max_frames, **_k)
        if button.upper() == "A" and st.facing == "UP" and (14, 7) in {
            (int(o.x), int(o.y)) for o in st.visible_objects if getattr(o, "kind", "") == "fossil"
        }:
            self.taps += 1
            if self.taps >= self.taps_to_take:
                st.visible_objects = [o for o in st.visible_objects
                                      if (int(o.x), int(o.y)) != (14, 7)]
        return ok, st


def _ctx(driver, state):
    ctx = SkillContext(driver, WORLD, rom_ref=None, guard=LoopGuard())
    ctx.state = state
    ctx.ledger = None
    return ctx


def test_live_fossil_objects_are_avoided_but_pack_entries_are_not():
    # Pack lists both fossils forever; without RAM objects they must not seal the
    # corridor (the freed tile has to be walkable after pickup).
    st = make_state(map_name="MtMoon_B2F", x=14, y=8)
    avoid = _visible_object_avoid(st, WORLD)
    assert (13, 7) not in avoid and (14, 7) not in avoid
    # A live fossil object is a solid tile in game -> avoid it, plus the other live one.
    st.visible_objects = [_fossil(13, 7), _fossil(14, 7)]
    avoid2 = _visible_object_avoid(st, WORLD)
    assert (13, 7) in avoid2 and (14, 7) in avoid2


def test_navigate_takes_adjacent_fossil_when_corridor_is_blocked():
    st = make_state(map_name="MtMoon_B2F", x=14, y=8, ui_screen="OVERWORLD")
    st.facing = "DOWN"
    st.visible_objects = [_fossil(13, 7), _fossil(14, 7)]
    drv = FossilDriver(WORLD, st, taps_to_take=3)
    ctx = _ctx(drv, st)
    skill = NavigateSkill("CeruleanCity")
    out = skill.step(ctx)
    assert out.status == "running"
    assert "took fossil at (14,7)" in out.detail
    assert out.progress is True
    assert st.facing == "UP"
    assert all((int(o.x), int(o.y)) != (14, 7) for o in st.visible_objects)
    assert drv.actions.count("tap:A") >= 3
    # The freed corridor tile is no longer avoided, so the next step plans the walk out.
    avoid = _visible_object_avoid(st, WORLD)
    assert (14, 7) not in avoid and (13, 7) in avoid


def test_take_visible_fossil_noop_without_fossil_objects():
    st = make_state(map_name="MtMoon_B2F", x=14, y=8)
    drv = FakeWorldDriver(WORLD, st)
    ctx = _ctx(drv, st)
    assert _take_visible_fossil(ctx, st) is None
    assert drv.actions == []
