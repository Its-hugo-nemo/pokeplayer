"""CutTree candidates: only trees that gate a route to another map are worth cutting.

Cut trees regrow on every map reload, so a tree that opens a dead-end pocket or
sits in an area already reachable from the other side must not be offered.
"""
from __future__ import annotations

from src.v10.planner import Planner
from src.v10.ledger import ProgressLedger
from src.v10.world import World
from tests.v10_fixtures import make_mon, make_state

WORLD = World.load()


def _cut_targets(state, world=WORLD):
    pl = Planner(world)
    tasks = pl.candidate_tasks(state, ProgressLedger.from_state(state, world, extra={"dex_owned": set()}))
    return {(t.param_dict.get("map"), int(t.param_dict.get("x")), int(t.param_dict.get("y")))
            for t in tasks if t.kind == "cut_tree"}


def test_route25_dead_end_tree_not_offered_from_cerulean():
    st = make_state(map_name="CeruleanCity", x=39, y=30,
                    party=[make_mon(level=20, moves=["Tackle", "Cut"])])
    assert ("Route25", 30, 3) not in _cut_targets(st)
    # the tree that seals Route 9's pocket is not structural either
    assert ("Route9", 2, 8) not in _cut_targets(st)


def test_structural_gate_trees_still_offered():
    st = make_state(map_name="CeruleanCity", x=39, y=30,
                    party=[make_mon(level=20, moves=["Tackle", "Cut"])])
    targets = _cut_targets(st)
    assert ("Route2", 11, 13) in targets          # opens Mt Moon / Pallet side
    assert ("VermilionCity", 19, 24) in targets   # opens Vermilion Gym


def test_cut_tree_opens_route_helper_semantics():
    reach = WORLD.reachable_region_nodes("CeruleanCity", (39, 30))
    assert WORLD.cut_tree_opens_route("VermilionCity", (19, 24), reach) is True
    assert WORLD.cut_tree_opens_route("Route25", (30, 3), reach) is False
    # both sides of the Route 9 tree are already reachable from Cerulean
    assert WORLD.cut_tree_opens_route("Route9", (2, 8), reach) is False
