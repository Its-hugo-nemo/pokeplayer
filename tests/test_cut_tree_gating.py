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


def test_structural_cut_trees_is_static_and_position_independent():
    s = WORLD.structural_cut_trees()
    assert ("VermilionCity", 19, 24) in s      # opens Vermilion Gym
    assert ("Route2", 11, 13) in s             # opens Mt Moon / Pallet side
    assert ("Route25", 30, 3) not in s         # dead-end tree
    assert ("Route9", 2, 8) not in s           # pocket reachable another way
    assert ("CeruleanCity", 26, 32) not in s
    # A runtime-blocked tile / another position must not flip the verdict.
    WORLD.note_blocked("CeruleanCity", (39, 20))
    try:
        st = make_state(map_name="Route9", x=2, y=10,
                        party=[make_mon(level=20, moves=["Tackle", "Cut"])])
        assert ("Route9", 2, 8) not in _cut_targets(st)
        assert ("Route9", 2, 8) not in WORLD.structural_cut_trees()
    finally:
        WORLD.clear_blocked("CeruleanCity")
