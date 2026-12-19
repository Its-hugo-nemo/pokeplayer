"""Tests for V10 region-aware routing (p1g, trace #6 follow-up).

`find_map_route` is map-level: it says Route4 -> CeruleanCity via the RIGHT
border, which is true on the map graph but unreachable on foot from Route 4's
west region (one-way ledges).  The real path is Route4 west -> MtMoon_1F warp ->
MtMoon_B1F -> MtMoon_B2F -> MtMoon_B1F -> Route4 east -> CeruleanCity.  The
region graph routes on (map, tile region) nodes so the Navigator plans that.
"""
from __future__ import annotations

from src.v10.skills import NavigateSkill, SkillContext
from src.v10.world import World
from tests.test_v10_ledges import LedgeRecordingDriver
from tests.v10_fixtures import make_mon, make_state

WORLD = World.load()


def test_route4_west_and_east_are_different_regions():
    west = WORLD.region_of("Route4", (11, 19))
    east = WORLD.region_of("Route4", (107, 10))
    assert west is not None and east is not None and west != east


def test_region_route_route4_west_to_cerulean_goes_through_mtmoon_cave():
    rr = WORLD.find_region_route("Route4", (11, 19), "CeruleanCity")
    assert rr is not None and rr
    assert rr[0].kind == "warp" and rr[0].to_map == "MtMoon_1F" and rr[0].warp_xy == (19, 5)
    maps = [e.to_map for e in rr]
    assert maps == ["MtMoon_1F", "MtMoon_B1F", "MtMoon_B2F", "MtMoon_B1F", "Route4", "CeruleanCity"]
    assert rr[-1].kind == "border" and rr[-1].direction == "RIGHT"


def test_region_route_route3_to_cerulean_gym():
    rr = WORLD.find_region_route("Route3", (72, 3), "CeruleanCity_Gym")
    assert rr is not None and len(rr) >= 6
    to_maps = [e.to_map for e in rr]
    assert "MtMoon_1F" in to_maps and to_maps[-1] == "CeruleanCity_Gym"


def test_region_route_same_region_is_empty_and_unknown_is_none():
    assert WORLD.find_region_route("Route4", (11, 19), "Route4", (12, 19)) == []
    assert WORLD.find_region_route("NoSuchMap", (1, 1), "Route4") is None
    assert WORLD.find_region_route("Route4", (11, 19), "NoSuchMap") is None
    # (107, 10) is the Cerulean-side land of Route 4; (107, 3) is the ledge strip
    # whose only old connection crossed Cerulean City water (elevation 3 -> 1).
    assert WORLD.find_region_route("Route4", (11, 19), "Route4", (107, 10)) is not None
    assert WORLD.find_region_route("Route4", (11, 19), "Route4", (107, 3)) is None


def test_navigator_from_route4_east_walks_to_right_border():
    st = make_state(map_name="Route4", x=32, y=5, party=[make_mon(level=15)])
    drv = LedgeRecordingDriver(WORLD, st)
    ctx = SkillContext(drv, WORLD)
    ctx.state = st
    out = NavigateSkill("CeruleanCity").step(ctx)
    assert out.status == "running"
    assert "RIGHT exit" in out.detail or "warp" in out.detail


def test_navigator_from_route4_west_starts_the_cave_route():
    st = make_state(map_name="Route4", x=11, y=19, party=[make_mon(level=15)])
    drv = LedgeRecordingDriver(WORLD, st)
    ctx = SkillContext(drv, WORLD)
    ctx.state = st
    out = NavigateSkill("CeruleanCity").step(ctx)
    assert out.status == "running", out
    # First hop is the warp to MtMoon_1F: the walk heads for (19,5) on Route4.
    assert ("warp" in out.detail or "(19, 5)" in out.detail or "warp" in out.action_key), (out.detail, out.action_key)


def test_catch_skill_walks_via_region_route_from_route4_west():
    from src.contracts import BagPocketItem
    from src.v10.ledger import ProgressLedger
    from src.v10.skills import CatchSkill

    st = make_state(map_name="Route4", x=11, y=19, party=[make_mon(level=24)])
    st.bag.poke_balls = [BagPocketItem(item_id=4, name="Poke Ball", qty=5)]
    drv = LedgeRecordingDriver(WORLD, st)
    ctx = SkillContext(drv, WORLD)
    ctx.state = st
    ctx.ledger = ProgressLedger.from_state(st, WORLD, extra={"dex_owned": {8}})
    out = CatchSkill("Route4", species_id=27).step(ctx)
    assert out.status == "running", out
    assert "nav" in out.action_key or "warp" in out.detail or "(19, 5)" in out.detail, (out.action_key, out.detail)


def test_catch_skill_on_grass_steps_to_adjacent_grass_instead_of_empty_walk():
    from src.contracts import BagPocketItem
    from src.v10.ledger import ProgressLedger
    from src.v10.skills import CatchSkill

    m = WORLD.map("Route3")
    grass = m.grass_tiles()
    # find a grass tile with a grass neighbour
    gx, gy = next(t for t in grass if any((t[0] + dx, t[1] + dy) in set(grass) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))))
    st = make_state(map_name="Route3", x=gx, y=gy, party=[make_mon(level=24)])
    st.bag.poke_balls = [BagPocketItem(item_id=4, name="Poke Ball", qty=5)]
    drv = LedgeRecordingDriver(WORLD, st)
    ctx = SkillContext(drv, WORLD)
    ctx.state = st
    ctx.ledger = ProgressLedger.from_state(st, WORLD, extra={"dex_owned": {8}})
    out = CatchSkill("Route3", species_id=29).step(ctx)
    assert out.status == "running"
    assert drv.actions, "expected one grass step (not an empty 0-tile walk)"
    assert (st.x, st.y) != (gx, gy)
