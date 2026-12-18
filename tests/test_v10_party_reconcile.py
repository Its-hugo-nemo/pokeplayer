"""Tests for V10 stale party-slot reconciliation and forced-switch handling.

Live trace #4 (Route3, tick 253): Rattata fainted while deployed at party slot 3.
FRLG swapped Rattata to slot 1 inside gPlayerParty while gBattlerPartyIndexes
still reported slot 3 (now the healthy Wartortle 65/68). The decoder therefore
named a healthy party mon as the active mon, the policy read the forced-switch
menu as an optional one and chose ``cancel_switch``, B does nothing on a forced
menu, and the loop guard latched ``stalled`` forever.
"""
from __future__ import annotations

from typing import List

from src.contracts import GameStateV2, LiveOwnBattler
from src.menu_fsms import MenuResult
from src.ram_decoder import reconcile_active_party_slot
from src.v10.battle_policy import choose_battle_action
from src.v10.runner import EngineV10
from src.v10.skills import BattleSkill, SkillContext
from src.v10.world import World
from tests.test_v10_stalls import ScriptedDriver
from tests.v10_fixtures import make_battle_state, make_mon

WORLD = World.load()


def _battler(hp: int, species_id: int = 19, level: int = 2, party_slot: int = 3) -> LiveOwnBattler:
    return LiveOwnBattler(
        battler_idx=0, party_slot=party_slot, species_id=species_id, species="Rattata",
        level=level, hp=hp, max_hp=13, atk=10, defn=10, spe=10, spa=10, spd=10,
        type1=0, type2=0, ability_id=0, held_item_id=0,
    )


def _swapped_party() -> List[object]:
    """Trace #4 party after the faint swap: fainted Rattata slot 1, Wartortle slot 3."""
    return [
        make_mon(slot=1, species_id=19, species="Rattata", level=2, hp=0, max_hp=13),
        make_mon(slot=2, species_id=56, species="Mankey", level=5, hp=0, max_hp=19),
        make_mon(slot=3, species_id=8, species="Wartortle", level=24, hp=65, max_hp=68),
        make_mon(slot=4, species_id=21, species="Spearow", level=3, hp=0, max_hp=15),
    ]


class _SwitchFSM:
    """Fake battle FSM that records switching actions."""

    def __init__(self, driver: ScriptedDriver) -> None:
        self.driver = driver
        self.actions: List[str] = []

    def execute_switch(self, slot: int, expected_mon=None) -> MenuResult:
        self.actions.append(f"switch:{slot}")
        return MenuResult(True, "OK", f"switched to {slot}", self.driver._current_state())

    def execute_move(self, slot: int, target_index: int = 0) -> MenuResult:
        self.actions.append(f"move:{slot}")
        return MenuResult(True, "OK", f"used move {slot}", self.driver._current_state())


# ----- pure reconciliation helper ------------------------------------------------

def test_reconcile_relocates_stale_index_after_faint_swap():
    party = _swapped_party()
    # gBattlerPartyIndexes still says slot 3; gBattleMons[0] is Rattata 0 HP at slot 1.
    assert reconcile_active_party_slot(party, 3, 19, 0, 2) == 1


def test_reconcile_keeps_matching_slot():
    party = _swapped_party()
    assert reconcile_active_party_slot(party, 3, 8, 65, 24) == 3


def test_reconcile_same_species_prefers_matching_hp_then_level():
    party = [
        make_mon(slot=1, species_id=19, species="Rattata", level=2, hp=0, max_hp=13),
        make_mon(slot=2, species_id=19, species="Rattata", level=4, hp=11, max_hp=20),
    ]
    # Indexed slot 2 is already Rattata -> unchanged.
    assert reconcile_active_party_slot(party, 2, 19, 11, 4) == 2
    # Indexed slot 3 (out of range fallback) is never returned for a bad slot.
    assert reconcile_active_party_slot(party, 5, 19, 0, 2) == 5
    # Stale index pointing at a different species relocates on HP match.
    party2 = [
        make_mon(slot=1, species_id=8, species="Wartortle", level=24, hp=65, max_hp=68),
        make_mon(slot=2, species_id=19, species="Rattata", level=4, hp=11, max_hp=20),
        make_mon(slot=3, species_id=19, species="Rattata", level=2, hp=0, max_hp=13),
    ]
    assert reconcile_active_party_slot(party2, 1, 19, 0, 2) == 3


def test_reconcile_no_match_returns_reported_slot():
    party = _swapped_party()
    assert reconcile_active_party_slot(party, 3, 150, 0, 70) == 3
    assert reconcile_active_party_slot([], 1, 19, 0, 2) == 1


# ----- battle policy -------------------------------------------------------------

def test_policy_forced_switch_reads_battler_hp_not_stale_slot():
    st = make_battle_state(ui_screen="PARTY_MENU", party=_swapped_party())
    st.battle.active_own_slots = [3]           # stale index -> Wartortle (alive)
    st.battle.own_battlers = [_battler(hp=0)]  # truth: deployed Rattata fainted
    action, reason = choose_battle_action(st)
    assert action == {"tool": "battle_switch", "slot": 3}, reason


def test_policy_optional_party_menu_still_cancels():
    st = make_battle_state(ui_screen="PARTY_MENU", party=_swapped_party())
    st.battle.active_own_slots = [3]
    st.battle.own_battlers = [_battler(hp=65, species_id=8, level=24, party_slot=3)]
    action, reason = choose_battle_action(st)
    assert action == {"tool": "cancel_switch"}, reason


# ----- BattleSkill.cancel_switch -------------------------------------------------

def test_cancel_switch_returns_ok_when_b_leaves_party_menu():
    party_st = make_battle_state(ui_screen="PARTY_MENU", party=_swapped_party())
    party_st.battle.active_own_slots = [3]
    party_st.battle.own_battlers = [_battler(hp=65, species_id=8, level=24, party_slot=3)]
    action_st = make_battle_state(ui_screen="BATTLE_ACTION", party=_swapped_party())
    action_st.battle.active_own_slots = [3]
    driver = ScriptedDriver([party_st, action_st])
    ctx = SkillContext(driver=driver, world=WORLD)
    ctx.state = party_st
    fsm = _SwitchFSM(driver)
    ctx._fsms["battle"] = fsm

    ok, detail = BattleSkill()._execute(ctx, party_st, {"tool": "cancel_switch"})
    assert ok is True and detail == "cancelled switch"
    assert fsm.actions == []
    assert driver.taps == ["B"]


def test_cancel_switch_forced_menu_switches_to_healthy_bench():
    st = make_battle_state(ui_screen="PARTY_MENU", party=_swapped_party())
    st.battle.active_own_slots = [3]
    st.battle.own_battlers = [_battler(hp=0)]
    driver = ScriptedDriver([st])
    ctx = SkillContext(driver=driver, world=WORLD)
    ctx.state = st
    fsm = _SwitchFSM(driver)
    ctx._fsms["battle"] = fsm

    ok, detail = BattleSkill()._execute(ctx, st, {"tool": "cancel_switch"})
    assert ok is True
    assert "forced switch to slot 3 (Wartortle)" in detail
    assert fsm.actions == ["switch:3"]
    assert driver.taps == [], "forced-switch menu must not be sent a B press"


def test_cancel_switch_forced_menu_with_no_healthy_bench_is_terminal_without_b():
    all_fainted = [
        make_mon(slot=1, species_id=19, species="Rattata", level=2, hp=0, max_hp=13),
        make_mon(slot=3, species_id=8, species="Wartortle", level=24, hp=0, max_hp=68),
    ]
    st = make_battle_state(ui_screen="PARTY_MENU", party=all_fainted)
    st.battle.active_own_slots = [1]
    st.battle.own_battlers = [_battler(hp=0)]
    driver = ScriptedDriver([st])
    ctx = SkillContext(driver=driver, world=WORLD)
    ctx.state = st
    fsm = _SwitchFSM(driver)
    ctx._fsms["battle"] = fsm

    ok, detail = BattleSkill()._execute(ctx, st, {"tool": "cancel_switch"})
    assert ok is False
    assert "no healthy bench" in detail
    assert fsm.actions == []
    assert driver.taps == []


def test_cancel_switch_optional_menu_that_ignores_b_does_not_switch_or_latch():
    st = make_battle_state(ui_screen="PARTY_MENU", party=_swapped_party())
    st.battle.active_own_slots = [3]
    st.battle.own_battlers = [_battler(hp=65, species_id=8, level=24, party_slot=3)]
    driver = ScriptedDriver([st])
    ctx = SkillContext(driver=driver, world=WORLD)
    ctx.state = st
    fsm = _SwitchFSM(driver)
    ctx._fsms["battle"] = fsm

    ok, detail = BattleSkill()._execute(ctx, st, {"tool": "cancel_switch"})
    assert ok is False
    assert detail == "B did not leave PARTY_MENU"
    assert fsm.actions == []


# ----- runner unstick + escape re-arm -------------------------------------------

def test_unstick_battle_party_menu_switches_when_active_fainted():
    st = make_battle_state(ui_screen="PARTY_MENU", party=_swapped_party())
    st.battle.active_own_slots = [3]
    st.battle.own_battlers = [_battler(hp=0)]
    driver = ScriptedDriver([st])
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD)
    fsm = _SwitchFSM(driver)
    eng.ctx._fsms["battle"] = fsm

    eng._unstick_battle(st)
    assert fsm.actions == ["switch:3"]


def test_battle_escape_bound_rearms_instead_of_latching_stalled():
    stuck = make_battle_state(ui_screen="BATTLE_ACTION", party=_swapped_party())
    stuck.battle.active_own_slots = [3]
    stuck.battle.own_battlers = [_battler(hp=65, species_id=8, level=24, party_slot=3)]
    driver = ScriptedDriver([stuck])
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD, max_same_action=1)
    fsm = _SwitchFSM(driver)
    eng.ctx._fsms["battle"] = fsm

    results = [eng.tick() for _ in range(7)]
    stalled_idx = [i for i, r in enumerate(results) if r.status == "stalled"]
    assert stalled_idx, "expected one stalled at the escape bound"
    first = stalled_idx[0]
    assert first + 1 < len(results)
    assert results[first + 1].stalled is False
    assert results[first + 1].status == "running"
    # The re-armed tick acts again instead of returning stalled forever.
    assert results[first + 1].action_key == results[0].action_key
    assert any(o.get("event") == "battle_stall_rearm" for o in list(eng.recent_outcomes))
