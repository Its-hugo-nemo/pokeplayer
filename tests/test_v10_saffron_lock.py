"""Story-locked Saffron City: gate guards block entry until Tea is held."""
from __future__ import annotations

from types import SimpleNamespace

from src.contracts import BagPocketItem
from src.v10.planner import Planner
from src.v10.world import World
from tests.v10_fixtures import make_mon, make_state


def _no_tea():
    st = make_state(map_name="Route6_NorthEntrance", x=4, y=5, party=[make_mon(level=15)])
    st.bag.key_items = []
    return st


def _with_tea():
    st = _no_tea()
    st.bag.key_items = [BagPocketItem(item_id=1, name="Tea", qty=1)]
    return st


def test_saffron_is_locked_without_tea_and_unlocked_with_tea():
    w = World.load()
    st = _no_tea()
    w.set_state_locks(st)
    assert "SaffronCity" in w.locked_maps and "SaffronCity_Mart" in w.locked_maps
    # No route into Saffron or through it to its Mart.
    assert w.find_region_route("Route6_NorthEntrance", (4, 5), "SaffronCity_Mart", None) is None
    assert w.find_map_route("Route6_NorthEntrance", "SaffronCity_Mart") is None
    assert w.find_region_route("Route6_NorthEntrance", (4, 5), "SaffronCity", None) is None
    # The old shortcut to Lavender through Saffron is gone; with Saffron locked
    # no Saffron hop can appear in any route (Route9's CutTree / Route12's
    # Snorlax are the other seals, so Lavender is legitimately unreachable now).
    w2 = World.load()
    assert w2.find_region_route("Route6_NorthEntrance", (4, 5), "LavenderTown", None) is not None
    r = w.find_region_route("Route6_NorthEntrance", (4, 5), "LavenderTown", None)
    assert r is None or all(not e.to_map.startswith("SaffronCity") for e in r)
    assert w.find_region_route("Route6_NorthEntrance", (4, 5), "VermilionCity", None) is not None

    st2 = _with_tea()
    w.set_state_locks(st2)
    assert w.locked_maps == set()
    assert w.find_region_route("Route6_NorthEntrance", (4, 5), "SaffronCity_Mart", None) is not None
    assert w.find_map_route("Route6_NorthEntrance", "SaffronCity_Mart") is not None


def test_heal_and_restock_targets_skip_locked_saffron():
    w = World.load()
    w.set_state_locks(_no_tea())
    heal = w.heal_map_for("Route6_NorthEntrance")
    assert heal and not heal.startswith("SaffronCity")
    mart = Planner(w).nearest_mart("Route6_NorthEntrance")
    assert mart and not mart.startswith("SaffronCity")
    # With Tea the central Saffron Mart/Center become eligible again.
    w.set_state_locks(_with_tea())
    mart2 = Planner(w).nearest_mart("Route6_NorthEntrance")
    assert mart2 and mart2.startswith("SaffronCity")
