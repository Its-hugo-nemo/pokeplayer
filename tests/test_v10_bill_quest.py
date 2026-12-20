"""Tests for the Bill S.S. Ticket quest skill and Cerulean exit gate."""
from __future__ import annotations

from src.contracts import BagPocketItem, VisibleObject
from src.v10.ledger import ProgressLedger
from src.v10.planner import Planner, needs_bill_ss_ticket
from src.v10.skills import QuestSkill, SkillContext
from src.v10.world import World
from tests.test_v10_ledges import LedgeRecordingDriver
from tests.v10_fixtures import make_mon, make_state

WORLD = World.load()


def test_bill_quest_talks_to_clefairy_at_sea_cottage():
    st = make_state(map_name="Route25_SeaCottage", x=9, y=6, party=[make_mon(level=20)])
    st.visible_objects = [VisibleObject(object_id=1, x=10, y=6, facing="DOWN", gfx_id=113, kind="npc")]
    drv = LedgeRecordingDriver(WORLD, st)
    ctx = SkillContext(drv, WORLD)
    ctx.state = st
    out = QuestSkill("bill_ss_ticket").step(ctx)
    assert out.status == "running", out
    assert "talking to Bill" in out.detail
    assert "press:RIGHT" in drv.actions and "tap:A" in drv.actions


def test_bill_quest_talks_when_already_adjacent_and_facing():
    st = make_state(map_name="Route25_SeaCottage", x=9, y=6, party=[make_mon(level=20)])
    st.facing = "RIGHT"
    st.visible_objects = [VisibleObject(object_id=1, x=10, y=6, facing="DOWN", gfx_id=113, kind="npc")]
    drv = LedgeRecordingDriver(WORLD, st)
    ctx = SkillContext(drv, WORLD)
    ctx.state = st
    out = QuestSkill("bill_ss_ticket").step(ctx)
    assert out.status == "running", out
    assert "talking to Bill" in out.detail
    assert "tap:A" in drv.actions


def test_bill_quest_uses_pc_when_bill_is_in_teleporter():
    st = make_state(map_name="Route25_SeaCottage", x=4, y=6, party=[make_mon(level=20)])
    st.facing = "UP"
    drv = LedgeRecordingDriver(WORLD, st)
    ctx = SkillContext(drv, WORLD)
    ctx.state = st
    out = QuestSkill("bill_ss_ticket").step(ctx)
    assert out.status == "running", out
    assert "using Bill's PC" in out.detail
    assert "press:UP" in drv.actions and "tap:A" in drv.actions


def test_bill_quest_completes_when_ticket_owned():
    st = make_state(map_name="Route4", x=10, y=9, party=[make_mon(level=20)])
    st.bag.key_items = [BagPocketItem(item_id=1, name="S.S. Ticket", qty=1)]
    drv = LedgeRecordingDriver(WORLD, st)
    ctx = SkillContext(drv, WORLD)
    ctx.state = st
    out = QuestSkill("bill_ss_ticket").step(ctx)
    assert out.status == "done" and out.done, out


def test_planner_offers_bill_quest_after_cascade_without_ticket():
    st = make_state(map_name="Route4", x=10, y=9, party=[make_mon(level=20)], badges=["Boulder", "Cascade"])
    assert needs_bill_ss_ticket(st) is True
    ledger = ProgressLedger.from_state(st, WORLD, extra={"dex_owned": {8}})
    tasks = Planner(WORLD).candidate_tasks(st, ledger)
    assert any(t.kind == "quest" and t.param_dict.get("id") == "bill_ss_ticket" for t in tasks), [t.key for t in tasks]

    st.bag.key_items = [BagPocketItem(item_id=1, name="S.S. Ticket", qty=1)]
    assert needs_bill_ss_ticket(st) is False
    tasks2 = Planner(WORLD).candidate_tasks(st, ledger)
    # With the ticket held the Bill quest is done; the HM Cut quest becomes the
    # next offered quest (quest(id=hm_cut)), so no bill_ss_ticket quest remains.
    assert not any(t.kind == "quest" and t.param_dict.get("id") == "bill_ss_ticket" for t in tasks2), [t.key for t in tasks2]
