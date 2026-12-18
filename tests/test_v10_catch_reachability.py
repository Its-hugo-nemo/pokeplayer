"""Tests for V10 catch reachability (trace #5: Route 4 catch:nopath loop).

Live run after the party-slot fix reached Route 4 and the planner proposed
``catch map=Route4 species_id=72`` (Tentacool). Tentacool only appears in
``water_mons`` (surf) encounters on Route 4 — the catch skill walks in tall
grass only, so every attempt returned ``catch:nopath`` until the task pause
bound and the runner stalled. Separately, Route 4's one-way ledges leave 773 of
956 walkable tiles unable to reach its grass patch at all.
"""
from __future__ import annotations

from src.v10.ledger import ProgressLedger
from src.v10.planner import Planner
from src.v10.world import World
from tests.v10_fixtures import make_mon, make_state

WORLD = World.load()


def test_catch_candidates_exclude_water_only_species():
    p = Planner(WORLD)
    st = make_state(map_name="Route4", x=12, y=6, party=[make_mon(level=24)])
    ledger = ProgressLedger.from_state(st, WORLD, extra={"dex_owned": {8}})
    # Tentacool (72) on Route 4 is water_mons only -> not catchable by walking in grass.
    assert not [c for c in p.catch_candidates(ledger, [72]) if c[1] == 72]
    # Nidoran F (29) has land_mons encounters -> still planned.
    cands = p.catch_candidates(ledger, [29])
    assert cands and cands[0][1] == 29


def test_catchable_encounter_slot_filter():
    assert Planner._catchable_encounter({"slot": "land_mons"})
    assert not Planner._catchable_encounter({"slot": "water_mons"})
    assert not Planner._catchable_encounter({"slot": "fishing:fishing_mons"})
    assert not Planner._catchable_encounter({"slot": "rock_smash_mons"})
    assert not Planner._catchable_encounter({})


def test_nearest_reachable_grass_returns_walkable_path():
    # On Route 3 from a walkable tile the nearest grass tile has a path.
    target, path = WORLD.nearest_reachable_grass("Route3", (10, 9))
    assert target is not None and path is not None
    assert path[-1] == target


def test_nearest_reachable_grass_none_when_ledges_block_all_grass():
    # Route 4: one-way ledges strand most tiles away from the grass patch.
    assert WORLD.nearest_reachable_grass("Route4", (10, 1)) == (None, None)
    target, path = WORLD.nearest_reachable_grass("Route4", (75, 10))
    assert path is not None or target is None  # adjacent tile is walkable/grass either way


def test_nearest_reachable_grass_unknown_map():
    assert WORLD.nearest_reachable_grass("NoSuchMap", (1, 1)) == (None, None)
