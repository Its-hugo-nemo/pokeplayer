"""Tier-2 fixes: bag pockets, egg zip, lesson bookkeeping, macro gates, world caches, policy fallback."""
from __future__ import annotations

from src.memory_v3 import is_control_note
from src.menu_fsms import PCStorageFSM
from src.v10.battle_policy import choose_battle_action
from src.v10.ledger import ProgressLedger
from src.v10.memory import MAX_LESSONS, ModelMemory
from src.v10.world import World
from tests.v10_fixtures import FakeWorldDriver, make_battle_state, make_mon, make_state

WORLD = World.load()


def test_memory_control_regex_accepts_cycling_and_gateway_game_facts():
    assert not is_control_note("Cycling Road requires the Bicycle")
    assert not is_control_note("Route16_NorthEntrance is the gateway to Cycling Road")
    assert is_control_note("Lab door (16,13) is currently unresponsive/cycling.")


def test_pc_withdraw_rejects_out_of_range_slot_before_moving_cursor():
    st = make_state(ui_screen="PC_STORAGE")
    driver = FakeWorldDriver(WORLD, st)
    res = PCStorageFSM(driver).withdraw(box=1, box_slot=31)
    assert res.ok is False and "out of range" in res.detail


def test_lesson_bind_without_value_is_rejected():
    mem = ModelMemory()
    applied, errors = mem.apply_patch({
        "lessons_add": [{"text": "Use type advantage", "evidence_step": 5,
                         "bind_kind": "map", "bind_value": ""}]
    }, ledger=ProgressLedger(), world=WORLD, step=10)
    assert errors and any("bind_value" in e for e in errors)
    assert not mem.lessons


def test_lessons_add_reports_only_newly_added_ids():
    mem = ModelMemory()
    led = ProgressLedger()
    for i in range(MAX_LESSONS - 2):  # leave room for exactly two additions
        mem.lessons.append({"id": 1000 + i, "text": f"old lesson {i}", "created_step": 1,
                            "expires_step": 10 ** 9})
    mem._next_lesson_id = 5000
    before = {l["id"] for l in mem.lessons}
    applied, errors = mem.apply_patch({
        "lessons_add": [{"text": "new lesson A", "evidence_step": 5},
                        {"text": "new lesson B", "evidence_step": 5},
                        {"text": "new lesson C", "evidence_step": 5},
                        {"text": "new lesson D", "evidence_step": 5}]
    }, ledger=led, world=WORLD, step=10)
    added_ids = set(applied["lessons_add"])
    after_new = {l["id"] for l in mem.lessons} - before
    assert added_ids == after_new == {5000, 5001}


def test_macro_summary_includes_retry_after_step():
    mem = ModelMemory()
    key = "challenge(kind=gym,order=1)"
    for step in (1, 2, 3, 4):
        mem.record_attempt(key, ProgressLedger(), step, outcome="failed", reason="x")
    row = mem.macro_summary()[0]
    assert row["task_key"] == key
    assert row["retry_after_step"] > 4


def test_invalidate_region_caches_clears_internal_edge_cache():
    w = World.load()
    w._internal_region_edge_cache = {"Route3": {1: []}}
    w._invalidate_region_caches("Route3")
    assert "Route3" not in w._internal_region_edge_cache


def test_battle_policy_without_advisor_picks_a_pp_move_not_struggle():
    st = make_battle_state()
    action, reason = choose_battle_action(st, {})
    assert action["tool"] == "battle_move", reason


def test_battle_policy_without_advisor_does_not_throw_at_full_hp():
    st = make_battle_state(battle_type="WILD", poke_balls=[(4, "Poke Ball", 5)])
    st.battle.visible_enemies[0].hp_pct = 100
    action, reason = choose_battle_action(st, {}, intent="catch")
    assert action["tool"] != "battle_catch", reason
