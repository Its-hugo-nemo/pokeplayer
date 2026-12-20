"""HM01 Cut quest + CutTree unblocking world/planner wiring."""
from __future__ import annotations

from src.contracts import BagPocketItem
from src.v10.memory import ModelMemory
from src.v10.ledger import ProgressLedger
from src.v10.planner import Planner, needs_hm_cut, party_knows_cut
from src.v10.skills import CutTreeSkill, QuestSkill, SkillContext, build_skill, party_knows_cut as sk_knows_cut
from src.v10.world import World
from tests.v10_fixtures import make_mon, make_state


def _state(party=None, with_ticket=False, map_name="VermilionCity", x=15, y=6):
    st = make_state(map_name=map_name, x=x, y=y, party=party or [make_mon(level=20)])
    if with_ticket:
        st.bag.key_items = [BagPocketItem(item_id=265, name="S.S. Ticket", qty=1)]
    return st


def test_world_mark_cut_tree_opens_vermilion_gym_path_and_persists(tmp_path):
    w = World.load()
    # Vermilion Gym is sealed by a CutTree at (19,24) on a one-tile corridor.
    assert (19, 24) in w.static_object_tiles("VermilionCity")
    assert w.find_region_route("VermilionCity", (15, 6), "VermilionCity_Gym") is None
    w.sync_cut_tree_visit("VermilionCity")
    # engine must not treat it as a wall once cut on the current visit
    w.mark_cut_tree("VermilionCity", (19, 24))
    assert w.is_cut_tree("VermilionCity", (19, 24))
    assert (19, 24) not in w.static_object_tiles("VermilionCity")
    assert w.find_region_route("VermilionCity", (15, 6), "VermilionCity_Gym") is not None
    w.sync_cut_tree_visit("VermilionCity")  # still the same visit: stays cut
    assert w.is_cut_tree("VermilionCity", (19, 24))
    w.sync_cut_tree_visit("Route9")  # leaving the map clears it (trees regrow)
    assert not w.is_cut_tree("VermilionCity", (19, 24))
    assert (19, 24) in w.static_object_tiles("VermilionCity")


def test_planner_offers_hm_cut_before_cut_and_cut_tree_after_cut():
    w = World.load()
    pl = Planner(w)
    st = _state(with_ticket=True)
    assert needs_hm_cut(st) and not party_knows_cut(st)
    tasks = pl.candidate_tasks(st, ProgressLedger.from_state(st, w, extra={"dex_owned": set()}))
    keys = [t.key for t in tasks]
    assert any(t.kind == "quest" and t.param_dict.get("id") == "hm_cut" for t in tasks)
    assert not any(t.kind == "cut_tree" for t in tasks)

    cut_mon = make_mon(level=20, moves=["Tackle", "Tail Whip", "Cut", "Quick Attack"])
    st2 = _state(party=[cut_mon], with_ticket=True)
    assert party_knows_cut(st2) and sk_knows_cut(st2)
    assert not needs_hm_cut(st2)
    tasks2 = pl.candidate_tasks(st2, ProgressLedger.from_state(st2, w, extra={"dex_owned": set()}))
    cuts = [t for t in tasks2 if t.kind == "cut_tree"]
    assert cuts, [t.key for t in tasks2]
    assert any(t.param_dict.get("map") == "VermilionCity" and int(t.param_dict.get("x")) == 19
               and int(t.param_dict.get("y")) == 24 for t in cuts)


def test_quest_hm_cut_completes_when_party_knows_cut_and_build_skill():
    st = _state(party=[make_mon(level=20, moves=["Tackle", "Tail Whip", "Cut", "Quick Attack"])])
    ctx = SkillContext(driver=None, world=World.load())
    ctx.state = st
    out = QuestSkill("hm_cut").step(ctx)
    assert out.done and out.progress
    from src.v10.planner import Task
    sk = build_skill(Task("cut_tree", (("map", "VermilionCity"), ("x", 19), ("y", 24))), st, ctx.world, None)
    assert isinstance(sk, CutTreeSkill)
    # Without Cut the cut-tree skill fails fast with a typed prerequisite
    st_no = _state()
    ctx.state = st_no
    out0 = CutTreeSkill("VermilionCity", 19, 24).step(ctx)
    assert out0.status == "failed" and out0.reason == "cut_move"


def test_decorative_zero_script_pack_object_on_warp_tile_not_avoided():
    """SSAnne_2F_Corridor (30,2) is the CaptainsOffice warp with a scenery
    object (script 0x0) on it; the avoid set must not seal the warp."""
    from src.v10.skills import _visible_object_avoid
    w = World.load()
    st = _state(map_name="SSAnne_2F_Corridor", x=2, y=2)
    avoid = _visible_object_avoid(st, w)
    assert (30, 2) not in avoid


def test_cut_tree_live_visible_object_no_longer_avoided():
    """After a pack CutTree is cut its tile is walkable; a stale live
    visible_objects entry at that tile must not seal CeruleanCity's garden exit."""
    from types import SimpleNamespace
    from src.v10.skills import _visible_object_avoid
    w = World.load()
    w.mark_cut_tree("CeruleanCity", (26, 32))
    st = _state(map_name="CeruleanCity", x=19, y=31)
    st.visible_objects = [SimpleNamespace(x=26, y=32, gfx_id=95),
                          SimpleNamespace(x=12, y=30, gfx_id=23)]
    avoid = _visible_object_avoid(st, w)
    assert (26, 32) not in avoid
    assert (12, 30) in avoid
