"""Regression tests for the Route 2 CutTree routing deadlock (stuck 17:25-17:45 UTC).

The packed map marks CutTree tiles walkable.  The region graph therefore routed
from Route 2 (16,62)/(15,62) north through the gatehouse warp (18,46), whose
only path steps onto the CutTree at (16,62); the walk was BLOCKED, the task
failed, the commander re-picked the same order, repeat.  The real way north is
Viridian Forest (warp (5,51)).
"""
from __future__ import annotations

from src.v10.skills import _path_avoiding, _visible_object_avoid
from src.v10.world import World
from tests.v10_fixtures import make_state

WORLD = World.load()


def test_route2_cut_trees_are_region_walls():
    tiles = WORLD.static_object_tiles("Route2")
    assert (16, 62) in tiles and (15, 69) in tiles
    # the two tree-sealed halves are different regions now
    assert WORLD.region_of("Route2", (15, 62)) != WORLD.region_of("Route2", (18, 46))


def test_route2_to_pewter_goes_through_viridian_forest():
    route = WORLD.find_region_route("Route2", (15, 62), "PewterCity", None)
    assert route, "there must still be a route north"
    first = route[0]
    assert first.kind == "warp"
    assert first.warp_xy == (5, 51)
    assert first.to_map == "Route2_ViridianForest_SouthEntrance"


def test_navigator_from_stuck_tile_walks_toward_the_forest_gate():
    st = make_state(map_name="Route2", x=15, y=62)
    avoid = _visible_object_avoid(st, WORLD)
    path = _path_avoiding(WORLD, "Route2", (15, 62), (5, 51), avoid, allow_goal_blocked=True, avoid_warps=True)
    assert path is not None and path[0] == (14, 62)  # west, not RIGHT into the tree
    assert (16, 62) not in path


def test_path_avoiding_does_not_silently_cross_a_known_obstacle():
    # every path to the gatehouse warp crosses a CutTree: report unreachable (None)
    # instead of the old static fallback that walked into the tree again.
    st = make_state(map_name="Route2", x=15, y=62)
    avoid = _visible_object_avoid(st, WORLD)
    assert _path_avoiding(WORLD, "Route2", (15, 62), (18, 46), avoid,
                          allow_goal_blocked=True, avoid_warps=True) is None
