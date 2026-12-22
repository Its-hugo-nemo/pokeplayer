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


def test_cleared_cut_trees_do_not_hide_goal_candidates():
    """A cut tree that already succeeded is respawn maintenance, not an unlock.

    Regression: every executable cut_tree was treated as an exclusive unlock and
    hid train/challenge/explore/catch, so the bot looped between the same
    respawned trees for days.
    """
    from src.contracts import BagPocketItem
    from src.v10.memory import ModelMemory
    from src.v10.runner import EngineV10
    from tests.v10_fixtures import FakeWorldDriver

    st = make_state(map_name="VermilionCity", x=15, y=6,
                    party=[make_mon(level=47, moves=["Surf", "Bite", "Cut", "Water Gun"])],
                    badges=["Boulder", "Cascade"])
    st.bag.key_items = [BagPocketItem(item_id=265, name="S.S. Ticket", qty=1)]
    drv = FakeWorldDriver(WORLD, st)
    mem = ModelMemory()
    mem.goal_focus = "explore_world"
    mem.macro = {
        f"cut_tree(map={m},x={x},y={y})": {"attempts": 5, "outcome": "ok"}
        for (m, x, y) in WORLD.structural_cut_trees()
    }
    eng = EngineV10(bus=None, decoder=drv.decoder, driver=drv, world=WORLD,
                    commander=None, memory=mem)
    led = ProgressLedger.from_state(st, WORLD, extra={"dex_owned": set()})
    cands, _blocked = eng._build_decision_candidates(st, led, "fp")
    kinds = [t.kind for t in cands]
    assert "challenge" in kinds or "explore" in kinds or "catch" in kinds, kinds
    assert kinds and kinds[0] != "cut_tree", kinds


def test_boxed_in_offers_only_the_cut_that_opens_the_route():
    """On Route2(18,26) with the (11,13) tree regrown, only cutting (11,13) helps."""
    from src.contracts import BagPocketItem
    from src.v10.memory import ModelMemory
    from src.v10.runner import EngineV10
    from tests.v10_fixtures import FakeWorldDriver

    st = make_state(map_name="Route2", x=18, y=26,
                    party=[make_mon(level=47, moves=["Surf", "Bite", "Cut", "Water Gun"])],
                    badges=["Boulder", "Cascade"])
    st.bag.key_items = [BagPocketItem(item_id=265, name="S.S. Ticket", qty=1)]
    WORLD.sync_cut_tree_visit("Route2")
    WORLD.mark_cut_tree("Route2", (18, 26))
    drv = FakeWorldDriver(WORLD, st)
    mem = ModelMemory()
    mem.goal_focus = "explore_world"
    mem.macro = {
        f"cut_tree(map={m},x={x},y={y})": {"attempts": 5, "outcome": "ok"}
        for (m, x, y) in WORLD.structural_cut_trees()
    }
    eng = EngineV10(bus=None, decoder=drv.decoder, driver=drv, world=WORLD,
                    commander=None, memory=mem)
    led = ProgressLedger.from_state(st, WORLD, extra={"dex_owned": set()})
    try:
        cands, blocked = eng._build_decision_candidates(st, led, "fp-boxed")
        keys = [t.key for t in cands]
        assert "cut_tree(map=Route2,x=11,y=13)" in keys, keys
        assert "cut_tree(map=VermilionCity,x=19,y=24)" not in keys, keys
        assert "cut_tree(map=VermilionCity,x=19,y=24)" in blocked
    finally:
        WORLD.cut_trees.discard(("Route2", 18, 26))
        WORLD.sync_cut_tree_visit("Route2")


def test_commander_select_forces_the_cut_that_opens_the_blocked_route():
    """Boxed in: the cut is chosen by the harness, no model call needed."""
    from src.contracts import BagPocketItem
    from src.v10.memory import ModelMemory
    from src.v10.runner import EngineV10
    from tests.v10_fixtures import FakeWorldDriver

    class _NoModel:
        def propose(self, *a, **k):
            raise AssertionError("model must not be called for a forced cut")

    st = make_state(map_name="Route2", x=18, y=26,
                    party=[make_mon(level=47, moves=["Surf", "Bite", "Cut", "Water Gun"])],
                    badges=["Boulder", "Cascade"])
    st.bag.key_items = [BagPocketItem(item_id=265, name="S.S. Ticket", qty=1)]
    WORLD.sync_cut_tree_visit("Route2")
    WORLD.mark_cut_tree("Route2", (18, 26))
    drv = FakeWorldDriver(WORLD, st)
    mem = ModelMemory()
    mem.goal_focus = "explore_world"
    mem.macro = {
        f"cut_tree(map={m},x={x},y={y})": {"attempts": 5, "outcome": "ok"}
        for (m, x, y) in WORLD.structural_cut_trees()
    }
    eng = EngineV10(bus=None, decoder=drv.decoder, driver=drv, world=WORLD,
                    commander=_NoModel(), memory=mem)
    led = ProgressLedger.from_state(st, WORLD, extra={"dex_owned": set()})
    try:
        sel = eng._commander_select(st, led, "fp-boxed-sel")
        assert sel["task"] is not None
        assert sel["task"].key == "cut_tree(map=Route2,x=11,y=13)", sel["task"].key
    finally:
        WORLD.cut_trees.discard(("Route2", 18, 26))
        WORLD.sync_cut_tree_visit("Route2")
