"""Tests for the closed-loop party-menu input actuator (menu_fsms.PartyMenuActuator).

Barrett's class-of-bug fix: menu actions must be button-level and verified against
RAM after EVERY press — never canned sequences that assume where the cursor is.
The fake below models the FRLG party menu from pret/pokefirered src/party_menu.c:

* gPartyMenu.slotId (+9) cursor, action (+11); battles use the DOUBLE layout where
  UP/DOWN step linearly through live slots, skipping empty ones, and land on
  CANCEL (7) at the ends;
* A on a mon opens the "Do what with this PKMN?" window, cursor 0 = SHIFT /
  SEND OUT -> CursorCB_SendMon -> TrySwitchInPokemon; cursor 1 = SUMMARY;
  B selects CANCEL and only closes the window;
* B on the mon list is ignored for PARTY_ACTION_SEND_OUT (forced) and cancels
  for PARTY_ACTION_CHOOSE_MON (optional);
* TrySwitchInPokemon rejects a fainted / already-deployed mon with a message and
  stays in the menu; keys are dropped while the window is still opening.
"""
from __future__ import annotations

import struct
from dataclasses import replace
from types import SimpleNamespace

from src.contracts import LiveOwnBattler
from src.menu_fsms import BattleInputFSM, MenuResult, PartyMenuActuator
from src.ram_decoder import FairPlayRAMDecoder
from src.symbols import SymbolRegistry
from src.v10.battle_policy import choose_battle_action
from src.v10.skills import BattleSkill, SkillContext
from src.v10.world import World
from tests.fake_emulator import FakeEmulator, build_test_rom_ref
from tests.test_v10_stalls import ScriptedDriver
from tests.v10_fixtures import make_battle_state, make_mon

WORLD = World.load()
PROMPT = "Do what with this PKMN?"


class FakePartyDriver:
    """Models the FRLG in-battle party menu mechanics (see module docstring)."""

    def __init__(self, party, *, slot=0, action=0, layout=1, overlay=False,
                 dialog_immediate=True, open_delay=0, reject_msg=None,
                 first_overlay_cursor=0, ignore_dpad=False, ui="PARTY_MENU",
                 own_battler_hp=0):
        st = make_battle_state(ui_screen=ui, party=party)
        st.battle.active_own_slots = [1]
        st.battle.own_battlers = [LiveOwnBattler(
            battler_idx=0, party_slot=party[0].slot, species_id=party[0].species_id,
            species=party[0].species, level=party[0].level, hp=own_battler_hp,
            max_hp=party[0].max_hp, atk=10, defn=10, spe=10, spa=10, spd=10,
            type1=0, type2=0, ability_id=0, held_item_id=0,
        )] if own_battler_hp is not None else []
        st.party_menu_slot = slot
        st.party_menu_action = action
        st.party_menu_layout = layout
        st.dialogue = PROMPT if overlay else ""
        self.st = st
        self.frames = 0
        self.overlay = overlay
        self.overlay_ready = 0
        self.overlay_cursor = 0
        self.first_overlay_cursor = first_overlay_cursor
        self._opens = 0
        self.dialog_immediate = dialog_immediate
        self.open_delay = open_delay
        self.reject_msg = reject_msg
        self.ignore_dpad = ignore_dpad
        self.dropped_next = 0
        self.dropped = 0
        self.presses = []
        self.switched_to = None
        self.b_ignored = 0
        self.decoder = SimpleNamespace(read_state=lambda: self.st)

    def _advance(self, frames: int = 1) -> None:
        for _ in range(frames):
            self.frames += 1
            if self.overlay and self.frames >= self.overlay_ready and not self.st.dialogue:
                self.st = replace(self.st, dialogue=PROMPT)

    def _key(self, button: str) -> None:
        if self.st.ui_screen == "SUMMARY_SCREEN":
            if button == "B":
                self.st = replace(self.st, ui_screen="PARTY_MENU", dialogue="")
                self.overlay = False
                self.overlay_cursor = 0
            return
        if self.st.ui_screen != "PARTY_MENU":
            return
        if self.overlay:
            if self.frames < self.overlay_ready:
                self.dropped += 1
                return
            if button == "UP":
                self.overlay_cursor = max(0, self.overlay_cursor - 1)
            elif button == "DOWN":
                self.overlay_cursor = min(2, self.overlay_cursor + 1)
            elif button == "B":
                self.overlay = False
                self.overlay_cursor = 0
                self.st = replace(self.st, dialogue="")
            elif button == "A":
                cur = self.overlay_cursor
                self.overlay = False
                self.overlay_cursor = 0
                if cur == 0:
                    if self.reject_msg:
                        self.st = replace(self.st, dialogue=self.reject_msg)
                    else:
                        self.switched_to = self.st.party_menu_slot
                        self.st = replace(self.st, ui_screen="BATTLE_ACTION", dialogue="")
                elif cur == 1:
                    self.st = replace(self.st, ui_screen="SUMMARY_SCREEN", dialogue="")
                else:
                    self.st = replace(self.st, dialogue="")
            return
        if button == "A":
            self.overlay = True
            self.overlay_ready = self.frames + self.open_delay
            self.overlay_cursor = self.first_overlay_cursor if self._opens == 0 else 0
            self._opens += 1
            self.st = replace(self.st, dialogue=PROMPT if self.dialog_immediate else "")
        elif button in ("UP", "DOWN"):
            if self.ignore_dpad:
                return
            if self.dropped_next > 0:
                self.dropped_next -= 1
                self.dropped += 1
                return
            n = len(self.st.party)
            cur = self.st.party_menu_slot
            if button == "DOWN":
                nxt = 0 if cur == 7 else (7 if cur >= n - 1 else cur + 1)
            else:
                nxt = 7 if cur == 0 else (n - 1 if cur == 7 else cur - 1)
            self.st = replace(self.st, party_menu_slot=nxt)
        elif button == "B":
            if self.st.party_menu_action == 1:      # SEND_OUT: B ignored (SE_FAILURE)
                self.b_ignored += 1
            else:                                    # CHOOSE_MON: B cancels
                self.st = replace(self.st, ui_screen="BATTLE_ACTION")

    def tap_button(self, button, predicate=None, max_frames=24):
        self.presses.append(button)
        self._key(button)
        self._advance(1)
        if predicate is None:
            return True, self.st
        elapsed = 0
        while elapsed < max_frames:
            if predicate(self.st):
                return True, self.st
            self._advance(1)
            elapsed += 1
        return bool(predicate(self.st)), self.st

    def _advance_one_frame(self) -> None:  # actuator polling helper
        self._advance(1)


def _party4():
    return [
        make_mon(slot=1, species_id=8, species="Wartortle", level=25, hp=0),
        make_mon(slot=2, species_id=56, species="Mankey", level=5, hp=19, max_hp=19, pid=111),
        make_mon(slot=3, species_id=21, species="Spearow", level=3, hp=15, max_hp=15, pid=222),
        make_mon(slot=4, species_id=19, species="Rattata", level=2, hp=13, max_hp=13, pid=333),
    ]


# ----- navigation: verified D-pad presses ---------------------------------------

def test_navigate_moves_cursor_with_verified_presses():
    drv = FakePartyDriver(_party4(), slot=0)
    res = PartyMenuActuator(drv).navigate(4)
    assert res.ok, res.detail
    assert drv.st.party_menu_slot == 3
    assert drv.presses == ["DOWN", "DOWN", "DOWN"]


def test_navigate_from_cancel_wraps_down_to_zero_then_to_target():
    drv = FakePartyDriver(_party4()[:2], slot=7)
    res = PartyMenuActuator(drv).navigate(2)
    assert res.ok, res.detail
    assert drv.st.party_menu_slot == 1
    assert drv.presses == ["DOWN", "DOWN"]


def test_navigate_up_when_target_is_above_cursor():
    drv = FakePartyDriver(_party4(), slot=3)
    res = PartyMenuActuator(drv).navigate(2)
    assert res.ok, res.detail
    assert drv.st.party_menu_slot == 1
    assert drv.presses == ["UP", "UP"]


def test_navigate_closes_context_overlay_with_b_before_moving():
    drv = FakePartyDriver(_party4(), slot=0, action=1, overlay=True)
    res = PartyMenuActuator(drv).navigate(2)
    assert res.ok, res.detail
    assert drv.st.party_menu_slot == 1
    assert drv.presses[0] == "B"
    assert drv.presses.index("B") < drv.presses.index("DOWN")


def test_navigate_retries_dropped_dpad_press():
    drv = FakePartyDriver(_party4(), slot=0)
    drv.dropped_next = 1
    res = PartyMenuActuator(drv).navigate(3)
    assert res.ok, res.detail
    assert drv.st.party_menu_slot == 2
    assert drv.dropped == 1
    assert drv.presses.count("DOWN") == 3           # one dropped + two effective


def test_navigate_fails_bounded_when_cursor_never_moves():
    drv = FakePartyDriver(_party4(), slot=0, ignore_dpad=True)
    res = PartyMenuActuator(drv).navigate(2)
    assert not res.ok
    assert res.status == "TIMEOUT"
    assert "Cursor stuck" in res.detail
    assert len(drv.presses) <= 4                    # bounded, no blind spam


# ----- confirm: selection window, summary detour, rejects -----------------------

def test_execute_switch_happy_path_optional_menu():
    drv = FakePartyDriver(_party4(), slot=0, action=0, own_battler_hp=0)
    res = BattleInputFSM(drv).execute_switch(2)
    assert res.ok, res.detail
    assert "Switch to slot 2" in res.detail
    assert drv.switched_to == 1
    assert drv.st.ui_screen == "BATTLE_ACTION"
    assert drv.b_ignored == 0 and "B" not in drv.presses


def test_confirm_retries_swallowed_a_while_window_still_opening():
    # Window prompt paints immediately, but input is ignored for 20 frames.
    drv = FakePartyDriver(_party4(), slot=1, action=1, open_delay=20, own_battler_hp=0)
    res = BattleInputFSM(drv).execute_switch(2)
    assert res.ok, res.detail
    assert drv.switched_to == 1
    assert drv.dropped >= 1
    assert drv.presses.count("A") >= 3
    assert "B" not in drv.presses


def test_confirm_backs_out_of_summary_window_cursor_and_retries():
    # First window opens with its cursor on SUMMARY (stray D-pad); retry must succeed.
    drv = FakePartyDriver(_party4(), slot=1, action=1, first_overlay_cursor=1,
                          own_battler_hp=0)
    res = BattleInputFSM(drv).execute_switch(2)
    assert res.ok, res.detail
    assert drv.switched_to == 1
    assert "B" in drv.presses
    assert drv.st.ui_screen == "BATTLE_ACTION"


def test_confirm_rejection_surfaces_rejected_and_stays_in_menu():
    drv = FakePartyDriver(_party4(), slot=1, action=1, reject_msg="MANKEY has no energy!",
                          own_battler_hp=0)
    res = BattleInputFSM(drv).execute_switch(2)
    assert not res.ok
    assert res.status == "REJECTED"
    assert "has no energy" in res.detail
    assert drv.st.ui_screen == "PARTY_MENU"
    assert drv.switched_to is None


def test_new_slot_selected_after_game_reorders_party():
    # Target resolved by PID: Wartortle (pid 0x12345678 default for slot1?) is
    # replaced by Python list order with explicit pids; target slot 3 = Spearow.
    party = [
        make_mon(slot=1, species_id=19, species="Rattata", level=2, hp=0, pid=11),
        make_mon(slot=2, species_id=8, species="Wartortle", level=25, hp=70, pid=22),
        make_mon(slot=3, species_id=21, species="Spearow", level=3, hp=15, max_hp=15, pid=33),
    ]
    drv = FakePartyDriver(party, slot=0, action=0)
    expected = party[2]
    res = BattleInputFSM(drv).execute_switch(3, expected_mon=expected)
    assert res.ok, res.detail
    assert drv.switched_to == 2                  # visual idx of Spearow


# ----- forced-menu truth (gPartyMenu.action) ------------------------------------

def test_forced_menu_action_byte_beats_healthy_hp_decode():
    party = [
        make_mon(slot=1, species_id=19, species="Rattata", level=2, hp=0, max_hp=13),
        make_mon(slot=2, species_id=56, species="Mankey", level=5, hp=19, max_hp=19),
        make_mon(slot=3, species_id=21, species="Spearow", level=3, hp=15, max_hp=15),
    ]
    st = make_battle_state(ui_screen="PARTY_MENU", party=party)
    st.party_menu_action = 1                      # SEND_OUT = forced replacement menu
    st.battle.active_own_slots = [1]
    st.battle.own_battlers = [LiveOwnBattler(
        battler_idx=0, party_slot=1, species_id=19, species="Rattata", level=2,
        hp=65, max_hp=68, atk=10, defn=10, spe=10, spa=10, spd=10, type1=0, type2=0,
        ability_id=0, held_item_id=0,
    )]                                            # stale healthy decode
    action, reason = choose_battle_action(st)
    assert action["tool"] == "battle_switch", reason
    assert action["slot"] in (2, 3)


def test_optional_menu_action_still_cancels():
    party = [
        make_mon(slot=1, species_id=8, species="Wartortle", level=25, hp=70, max_hp=74),
        make_mon(slot=2, species_id=56, species="Mankey", level=5, hp=19, max_hp=19),
    ]
    st = make_battle_state(ui_screen="PARTY_MENU", party=party)
    st.party_menu_action = 0
    st.battle.active_own_slots = [1]
    st.battle.own_battlers = []
    action, reason = choose_battle_action(st)
    assert action["tool"] == "cancel_switch", reason


def test_policy_excludes_rejected_slot():
    party = [
        make_mon(slot=1, species_id=19, species="Rattata", level=2, hp=0, max_hp=13),
        make_mon(slot=2, species_id=56, species="Mankey", level=5, hp=19, max_hp=19),
        make_mon(slot=3, species_id=21, species="Spearow", level=3, hp=15, max_hp=15),
    ]
    st = make_battle_state(ui_screen="PARTY_MENU", party=party)
    st.party_menu_action = 1
    st.battle.active_own_slots = [1]
    st.battle.own_battlers = [LiveOwnBattler(
        battler_idx=0, party_slot=1, species_id=19, species="Rattata", level=2,
        hp=0, max_hp=13, atk=10, defn=10, spe=10, spa=10, spd=10, type1=0, type2=0,
        ability_id=0, held_item_id=0,
    )]
    a1, _ = choose_battle_action(st)
    assert a1 == {"tool": "battle_switch", "slot": 2}
    a2, _ = choose_battle_action(st, excluded_slots={2})
    assert a2 == {"tool": "battle_switch", "slot": 3}


class _SwitchFSM:
    def __init__(self):
        self.actions = []

    def execute_switch(self, slot, expected_mon=None):
        self.actions.append(f"switch:{slot}")
        return MenuResult(True, "OK", f"switched to {slot}", None)


def test_cancel_switch_forced_by_action_byte_switches_instead_of_b():
    party = [
        make_mon(slot=1, species_id=19, species="Rattata", level=2, hp=0, max_hp=13),
        make_mon(slot=2, species_id=56, species="Mankey", level=5, hp=19, max_hp=19),
        make_mon(slot=3, species_id=21, species="Spearow", level=3, hp=15, max_hp=15),
    ]
    st = make_battle_state(ui_screen="PARTY_MENU", party=party)
    st.party_menu_action = 1
    st.battle.active_own_slots = [1]
    st.battle.own_battlers = [LiveOwnBattler(
        battler_idx=0, party_slot=1, species_id=19, species="Rattata", level=2,
        hp=65, max_hp=68, atk=10, defn=10, spe=10, spa=10, spd=10, type1=0, type2=0,
        ability_id=0, held_item_id=0,
    )]                                            # HP decode wrongly says alive
    drv = ScriptedDriver([st])
    ctx = SkillContext(driver=drv, world=WORLD)
    ctx.state = st
    fsm = _SwitchFSM()
    ctx._fsms["battle"] = fsm
    ok, detail = BattleSkill()._execute(ctx, st, {"tool": "cancel_switch"})
    assert ok is True, detail
    assert fsm.actions == ["switch:2"]             # switches, never presses B
    assert drv.taps == []


# ----- decoder: gPartyMenu offsets match pret/pokefirered ----------------------

def test_decoder_reads_gpartymenu_layout_action_and_slot2():
    sym = SymbolRegistry()
    emu = FakeEmulator(sym)
    dec = FairPlayRAMDecoder(emu, build_test_rom_ref(sym), sym)
    base = sym.addr("gPartyMenu")
    emu.write_u8(base + 8, (1 << 4) | 0x03)        # layout=1 (double), menuType=3
    emu.write_u8(base + 9, 2)                      # slotId
    emu.write_u8(base + 10, 5)                     # slotId2
    emu.write_u8(base + 11, 1)                     # action = SEND_OUT
    st = dec.read_state()
    assert st.party_menu_layout == 1
    assert st.party_menu_type == 3
    assert st.party_menu_slot == 2
    assert st.party_menu_slot2 == 5
    assert st.party_menu_action == 1
