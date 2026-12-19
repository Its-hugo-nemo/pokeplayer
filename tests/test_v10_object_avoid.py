"""Tests for avoiding visible NPC/object tiles in V10 pathing (trace #7).

Live soak: after the Mt Moon 1F trainer battle at (16,17) the trainer stands at
(15,17); the static world pack has no object positions, so the navigator kept
demanding "walking LEFT to (15,17)" and failed "blocked walking LEFT ... at (16,17)"
forever.  Visible object tiles from live RAM are now avoided first.
"""
from __future__ import annotations

from src.contracts import VisibleObject
from src.v10.skills import NavigateSkill, SkillContext, _visible_object_avoid
from src.v10.world import World
from tests.test_v10_ledges import LedgeRecordingDriver
from tests.v10_fixtures import make_mon, make_state

WORLD = World.load()


def test_visible_object_avoid_collects_other_tiles_only():
    st = make_state(map_name="MtMoon_1F", x=16, y=17, party=[make_mon(level=15)])
    st.visible_objects = [
        VisibleObject(object_id=1, x=15, y=17, facing="DOWN", gfx_id=1, kind="npc"),
        VisibleObject(object_id=2, x=16, y=17, facing="DOWN", gfx_id=1, kind="npc"),
    ]
    avoid = _visible_object_avoid(st)
    assert avoid == {(15, 17)}


def test_route_around_blocking_trainer_exists_with_avoid():
    # Without avoid the path from (16,17) to the warp (5,6) goes LEFT through (15,17).
    plain = WORLD.find_tile_path("MtMoon_1F", (16, 17), (5, 6), avoid_warps=True)
    assert plain is not None and plain[0] == (15, 17)
    safe = WORLD.find_tile_path("MtMoon_1F", (16, 17), (5, 6), avoid_warps=True, avoid={(15, 17)})
    assert safe is not None and (15, 17) not in safe


def test_navigator_avoids_visible_npc_tile_on_first_step():
    st = make_state(map_name="MtMoon_1F", x=16, y=17, party=[make_mon(level=15)])
    st.visible_objects = [
        VisibleObject(object_id=1, x=15, y=17, facing="DOWN", gfx_id=1, kind="npc"),
    ]
    drv = LedgeRecordingDriver(WORLD, st)
    ctx = SkillContext(drv, WORLD)
    ctx.state = st
    out = NavigateSkill("CeruleanCity").step(ctx)
    assert out.status == "running", out
    # The first walking step must not enter the NPC's tile.
    assert (st.x, st.y) != (15, 17)
    assert "blocked" not in out.detail
    assert getattr(drv, "actions", []), "navigator should have walked at least one tile"


def test_path_to_adjacent_avoid_falls_back_to_static():
    # Target tile surrounded by an avoided tile: fallback returns the static path.
    adj = WORLD.path_to_adjacent("Route4", (11, 19), (12, 5), avoid_warps=True, avoid={(12, 6)})
    assert adj is not None


def test_path_to_adjacent_strict_avoid_refuses_occupied_warp_approach():
    # Cerulean City House2 front door approach (30,12) is occupied by the
    # policeman before the S.S. Ticket; a warp path must not fall back through it.
    adj = WORLD.path_to_adjacent(
        "CeruleanCity", (29, 12), (30, 11), avoid_warps=True, allow_distance_2=False,
        avoid={(30, 12)}, fallback_without_avoid=False,
    )
    assert adj is None
    # Empty avoid must still search normally in strict mode (used by warps).
    adj2 = WORLD.path_to_adjacent(
        "Route5", (32, 0), (31, 31), avoid_warps=True, allow_distance_2=False,
        avoid=set(), fallback_without_avoid=False,
    )
    assert adj2 is not None


def test_navigator_fails_fast_when_warp_approach_is_occupied():
    st = make_state(map_name="CeruleanCity", x=29, y=12, party=[make_mon(level=15)])
    st.visible_objects = [
        VisibleObject(object_id=1, x=30, y=12, facing="DOWN", gfx_id=60, kind="npc"),
    ]
    drv = LedgeRecordingDriver(WORLD, st)
    ctx = SkillContext(drv, WORLD)
    ctx.state = st
    out = NavigateSkill("Route5").step(ctx)
    assert out.status == "failed", out
    assert out.action_key != "idle"
    assert "warp (30, 11) unreachable" in out.detail or "unreachable" in out.detail
    assert not any(a.startswith("walk:") for a in getattr(drv, "actions", [])), drv.actions
