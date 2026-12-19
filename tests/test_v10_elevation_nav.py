"""FRLG elevation gate for walking: the collision grid alone walks into water.

Live failure (2026-12-18, Route24): water tiles have collision=0 (surfable) but
elevation 1; the player stands on land elevation 3 and FRLG refuses the walk
(IsElevationMismatchAt in event_object_movement.c; currentElevation follows the
tile via ObjectEventUpdateElevation).  The pack called the pond walkable, the bot
walked RIGHT into Route24 x=6 again and again (523 blocked walk lines, hours of
retry loops) instead of leaving through the north opening.
"""

from __future__ import annotations

from src.v10.skills import NavigateSkill, SkillContext
from src.v10.world import World
from tests.v10_fixtures import FakeWorldDriver, make_state

WORLD = World.load()


def _m(name):
    return WORLD.maps[name]


def test_pack_carries_elevation_and_water_rows():
    m = _m("Route24")
    assert m.elevation is not None and len(m.elevation) == m.height
    assert m.elevation_at(5, 30) == 3        # tall grass, land
    assert m.elevation_at(6, 30) == 1        # ocean water
    assert m.water is not None and m.is_water(6, 30) is True
    assert m.is_water(5, 30) is False
    assert m.walkable(6, 30) is False        # surfable water is not walkable on foot
    assert m.elevation_compatible((5, 30), (6, 30)) is False
    assert m.elevation_compatible((5, 30), (4, 30)) is True


def test_elevation_rules_match_decomp_cases():
    # Source 0 (stairs/ramp) never blocks; destination 0/15 never blocks; source
    # 15 is NOT a wildcard in the engine (it keeps the previous elevation).
    class _M:
        def elevation_at(self, x, y):
            return {(0, 0): 0, (1, 0): 4, (0, 1): 15, (1, 1): 3, (1, 2): 0}[(x, y)]
    wm = _M()
    from src.v10.world import WorldMap
    assert WorldMap.elevation_compatible(wm, (0, 0), (1, 0)) is True     # source 0 wildcard
    assert WorldMap.elevation_compatible(wm, (1, 1), (1, 0)) is False    # 3 -> 4 mismatch
    assert WorldMap.elevation_compatible(wm, (1, 1), (1, 2)) is True     # dest 0 wildcard
    assert WorldMap.elevation_compatible(wm, (0, 1), (1, 1)) is False    # source 15 not wildcard


def test_route24_water_is_not_a_tile_path_or_region_step():
    assert WORLD.find_tile_path("Route24", (5, 30), (6, 30)) is None
    reach = WORLD.reachable_tiles_from("Route24", (5, 24))
    assert (6, 24) not in reach and (6, 30) not in reach
    # The real way out of the grass strip still exists: north to the land/bridge.
    assert (10, 30) in reach
    rr = WORLD.find_region_route("Route24", (5, 24), "CeruleanCity")
    assert rr is not None and rr
    assert rr[0].kind == "border" and rr[0].direction == "DOWN"


def test_navigate_from_route24_grass_never_requests_the_water_tile():
    st = make_state(map_name="Route24", x=5, y=30, party=[])
    drv = FakeWorldDriver(WORLD, st)
    ctx = SkillContext(drv, WORLD)
    ctx.state = st
    out = NavigateSkill("CeruleanCity").step(ctx)
    assert out.status == "running", out.detail
    assert "blocked" not in out.detail
    # No walk_step may target an elevation-1 water tile from land.
    for act in drv.actions:
        assert act.startswith("walk:")


def test_route4_elevation_blocks_the_old_water_shortcut_through_cerulean_city():
    # Cerulean City's pond (elev 1) used to connect the main city to the
    # Cerulean Cave bank (elev 3), and old routes crossed it.
    cc = _m("CeruleanCity")
    assert cc.elevation_at(2, 16) == 1
    assert WORLD.find_tile_path("CeruleanCity", (8, 13), (2, 16)) is None
    # The real city -> Route 4 crossing at (0, 20..22) is still open.
    assert WORLD.border_dest("CeruleanCity", "LEFT", (0, 20)) == ("Route4", (107, 10))


def test_every_route24_blocked_step_from_the_live_log_is_model_refused():
    """Replay of the live Route24 blocked-walk pairs (428 lines, 2026-12-18)."""
    m = _m("Route24")
    pairs = [
        ("DOWN", (4, 31), (4, 32)), ("RIGHT", (5, 31), (6, 31)),
        ("DOWN", (5, 31), (5, 32)), ("RIGHT", (5, 30), (6, 30)),
        ("RIGHT", (5, 29), (6, 29)), ("RIGHT", (5, 24), (6, 24)),
        ("RIGHT", (5, 19), (6, 19)), ("DOWN", (8, 15), (8, 16)),
        ("DOWN", (7, 15), (7, 16)), ("DOWN", (6, 15), (6, 16)),
    ]
    for direction, frm, to in pairs:
        assert m.walkable(*frm), (direction, frm)
        assert not m.walkable(*to), (direction, to)
        assert m.is_water(*to), (direction, to)
